const SAMPLE_BLOCK_COUNT = 12;
const KV_BUDGET_BYTES = 8 * 1024 ** 3;
const GROUP_COLORS = ["#79a8ff", "#ff82b2", "#56d9e8", "#ffc857", "#a58bff"];
const MEMORY_PARTS = [
  { key: "weights", label: "Model allocations", gib: 52, color: "#4f83ff" },
  { key: "runtime", label: "Runtime peak", gib: 12, color: "#8c6fe8" },
  { key: "kv", label: "KV budget", gib: 8, color: "#24afc4" },
  { key: "reserve", label: "Reserve", gib: 8, color: "#40495d" },
];
const STEP_MEANINGS = [
  "读取模型结构参数",
  "每层声明缓存形状与语义",
  "计算可用于 KV 的显存",
  "按缓存类型拆成管理组",
  "确定 block 数与布局描述符",
  "按 shared_by 分配 raw tensors",
  "初始化物理 Block 与 LRU 队列",
  "按 hash 查询并协调各 group 命中",
  "各 manager 预测新增 Block",
  "逐 manager 申请并更新引用",
  "block ID 映射到各 tensor 的 page",
  "释放引用并保留可复用缓存",
];

const steps = [
  {
    short: "HF config",
    phase: "Model configuration",
    title: model => `读取 ${model.name} 的 config.json`,
    description: model => `Hugging Face 配置提供模型结构输入。当前快照来自 ${model.repo}；它只描述模型，不直接包含 vLLM 的 KVCacheConfig。`,
    source: model => model.configUrl,
    calls: ["EngineArgs.create_model_config()", "ModelConfig(...) ", "get_config(...) ", "hf_config / hf_text_config"],
    activeCall: 3,
    formulaLabel: "模型类型",
    formula: ({ model }) => {
      const config = getCoreConfig(model.config);
      return `${config.model_type ?? "unknown"} · ${config.num_hidden_layers ?? config.num_layers ?? config.n_layer ?? "?"} layers`;
    },
    configStage: "hf",
    memoryFocus: "weights",
  },
  {
    short: "KV Spec",
    phase: "Model configuration",
    title: model => `各 Layer 上报 ${model.specs.length} 类 KVCacheSpec`,
    description: model => `${model.name} 的 layer 对象注册在 static_forward_context；vLLM 遍历实际 layer 并调用 get_kv_cache_spec()。同一个模型可以产生多种 spec。`,
    source: () => "vllm/v1/worker/gpu_model_runner.py → get_kv_cache_spec()",
    calls: ["GPUModelRunner.get_kv_cache_spec()", "iterate static_forward_context", "layer.get_kv_cache_spec(vllm_config)", "dict[layer_name, KVCacheSpec]"],
    activeCall: 3,
    formulaLabel: "Spec classes",
    formula: ({ model }) => model.specs.map(spec => `${spec.type}×${spec.count}`).join(" + "),
    configStage: "spec",
    memoryFocus: "weights",
  },
  {
    short: "Profile",
    phase: "Memory profiling",
    title: () => "执行显存画像并得到 KV Cache 预算",
    description: () => "Worker 运行 profile batch，扣除模型、激活峰值和可选 CUDA Graph 预算。为了公平比较不同架构，本实验台固定使用每 Worker 8 GiB KV budget。",
    source: () => "vllm/v1/worker/gpu_worker.py → determine_available_memory()",
    calls: ["determine_available_memory()", "memory_profiling(...) context", "model_runner.profile_run()", "available_kv_cache_memory_bytes"],
    activeCall: 3,
    formulaLabel: "归一化预算",
    formula: () => "available_kv_cache_memory = 8 GiB  // comparison baseline",
    memoryFocus: "runtime",
  },
  {
    short: "Groups",
    phase: "KV cache planning",
    title: (model, { plan }) => `把 Layer Spec 整理为 ${plan.groups.length} 个 KV cache groups`,
    description: (model, { plan }) => getModelKind(model) === "mamba"
      ? `先将 Attention 与 Mamba/linear state 的物理 page size 统一，再按 KVCacheSpec 分桶。当前内置模型得到 ${plan.groups.length} 个等 page 教学 group。`
      : `${model.name} 会先经过 get_kv_cache_groups() 的分支判断；下方面板明确显示当前是否进入 _get_kv_cache_groups_uniform_page_size。`,
    source: () => "vllm/v1/core/kv_cache_utils.py → get_kv_cache_groups()",
    calls: model => getModelKind(model) === "mamba"
      ? ["get_kv_cache_groups(kv_cache_specs)", "unify_kv_cache_spec_page_size(...) ", "_get_kv_cache_groups_uniform_page_size(...) ", "create_kv_cache_group_specs(...) "]
      : ["get_kv_cache_groups(kv_cache_specs)", "evaluate uniform/specialized branches", "build KVCacheGroupSpec", "layer_name → group_id mapping"],
    activeCall: 3,
    formulaLabel: "Group topology",
    formula: ({ plan }) => plan.groups.map(group => `G${group.id}:${group.spec} · ${group.layers} entries / ${group.modelLayers ?? group.layers} model layers`).join(" | "),
    configStage: "group",
    layoutStage: "pages",
    memoryFocus: "kv",
  },
  {
    short: "KV Config",
    phase: "KV cache planning",
    title: model => `生成 ${model.name} 的 KVCacheConfig`,
    description: () => "Core 用各 group 的 page bytes 和显存预算计算 num_blocks，并生成 Worker 分配 Tensor、Scheduler 创建 KVCacheManager 时共同使用的配置。",
    source: () => "vllm/v1/core/kv_cache_utils.py → get_kv_cache_configs()",
    calls: ["get_kv_cache_config_from_groups(...) ", "calculate group page bytes", "num_blocks = budget / bytes_per_block", "generate_scheduler_kv_cache_config(...)"],
    activeCall: 3,
    formulaLabel: "教学估算",
    formula: ({ plan }) => `floor(8 GiB / max(group pages=${formatBytes(plan.bytesPerBlock)})) ≈ ${formatInteger(plan.numBlocks)} blocks`,
    configStage: "kvconfig",
    layoutStage: "descriptors",
    memoryFocus: "kv",
  },
  {
    short: "Tensor",
    phase: "Worker initialization",
    title: model => `按 ${model.groups.length} 个 Group 分配并绑定 KV Tensor`,
    description: model => `${model.layout} 配置决定 raw allocation 的数量与 shared_by 关系。界面以 physical block b 为横切面，展示同一个 block ID 在各 raw tensor 中实际对应哪些 layer pages。`,
    source: () => "vllm/v1/worker/gpu_model_runner.py → initialize_kv_cache()",
    calls: ["initialize_from_config(kv_cache_config)", "initialize_kv_cache_tensors(...) ", "reshape by KVCacheSpec / backend", "bind_kv_cache(...)"],
    activeCall: 3,
    formulaLabel: "Storage mapping",
    formula: ({ plan }) => plan.rawTensorPlan.mode === "packed"
      ? `unique byte offsets → 1 packed torch.zeros allocation → ${plan.rawTensorPlan.physicalPageCount} page slots / block`
      : `${plan.tensorCount} KVCacheTensor plans → ${plan.rawTensorPlan.allocationCount} torch.zeros allocations → ${plan.rawTensorPlan.physicalPageCount} pages / block`,
    configStage: "kvconfig",
    layoutStage: "views",
    memoryFocus: "kv",
    tensors: true,
  },
  {
    short: "BlockPool",
    phase: "Scheduler ready",
    title: model => `为 ${model.groups.length} 个 Group 创建调度器元数据`,
    description: () => "Scheduler 的 KVCacheBlocks 以 tuple 按 group 保存 Block 列表；BlockPool 维护 block_id、ref_cnt、group-aware hash 与 free queue。页面用 12 个逻辑 Block 采样展示。",
    source: () => "vllm/v1/core/kv_cache_manager.py + block_pool.py",
    calls: ["Scheduler.__init__(kv_cache_config)", "KVCacheManager(...) ", "coordinator(single_type_managers)", "BlockPool(num_gpu_blocks)"],
    activeCall: 3,
    formulaLabel: "请求侧结构",
    formula: ({ model }) => `KVCacheBlocks.blocks = tuple[list[Block], ...]  // ${model.groups.length} groups`,
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
  },
  {
    short: "Prefix",
    phase: "Request scheduling",
    title: () => "按 Group 查询并对齐 Prefix Cache 命中",
    description: model => `每个 group 都有自己的 hash namespace 和 manager。${model.groups.length > 1 ? "HybridKVCacheCoordinator 反复调用各 manager 的 find_longest_cache_hit()，直到所有类型在同一 token 边界收敛。" : "单 group 直接采用该 manager 返回的最长连续命中。"}`,
    source: () => "vllm/v1/core/kv_cache_manager.py → get_computed_blocks()",
    calls: ["get_computed_blocks(request)", "coordinator.find_longest_cache_hit(...) ", "manager_cls.find_longest_cache_hit(...) per spec group", "fixed-point reconcile → KVCacheBlocks + hit_length"],
    activeCall: 3,
    formulaLabel: "请求分块",
    formula: ({ scenario, plan }) => `${scenario.requestedHitRate}% requested → ${scenario.hitBlocks} blocks / ${scenario.hitTokens} tokens (${scenario.effectiveHitRate.toFixed(1)}%) · ${plan.allocatedGroups} managers`,
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
    request: true,
    managerPhase: "lookup",
  },
  {
    short: "Check",
    phase: "Request scheduling",
    title: () => "计算各 Group 所需 Slot 并执行容量检查",
    description: () => "allocate_slots() 先释放窗口外不再需要的块，然后 coordinator 对每个 SingleTypeKVCacheManager 调用 get_num_blocks_to_allocate() 并求和。命中但 ref_cnt=0 的可驱逐块也计入容量成本，因为 touch 会把它们移出 free queue。",
    source: () => "vllm/v1/core/kv_cache_manager.py → allocate_slots()",
    calls: ["allocate_slots(request, num_new_tokens)", "remove_skipped_blocks(...) per manager", "Σ manager.get_num_blocks_to_allocate(...) ", "+ watermark / reserved_blocks", "required_blocks ≤ BlockPool.free ?"],
    activeCall: 4,
    formulaLabel: "Admission check",
    formula: ({ scenario }) => `${scenario.capacityCost} capacity cost = new ${scenario.totalNewPhysicalBlocks} + touched-hit ${scenario.totalHitPhysicalBlocks} ≤ ${formatInteger(scenario.poolCapacity)} free IDs`,
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
    request: true,
    capacityCheck: true,
    managerPhase: "check",
  },
  {
    short: "Allocate",
    phase: "Request scheduling",
    title: () => "从 BlockPool 申请并写入每个 Group 的 block table",
    description: model => `容量足够后先分两阶段处理命中块：所有 manager 先 touch 本地 hit，避免后续分配驱逐尚未 touch 的缓存；然后 coordinator 逐个调用 ${model.groups.length} 个 manager.allocate_new_blocks()。每个 manager 最终从共享 BlockPool 取得不同的物理 ID。`,
    source: () => "vllm/v1/core/block_pool.py → get_new_blocks()",
    calls: ["allocate_new_computed_blocks(): touch all groups first", "coordinator.allocate_new_blocks(...) ", "manager.allocate_new_blocks(...) per group", "BlockPool.get_new_blocks(n)", "popleft_n → evict old hash → ref_cnt 0→1"],
    activeCall: 4,
    formulaLabel: "分配结果",
    formula: ({ scenario, plan }) => scenario.fits
      ? `${plan.allocatedGroups} manager tables receive ${scenario.totalNewPhysicalBlocks} distinct physical blocks`
      : "return None  // insufficient free blocks",
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
    request: true,
    capacityCheck: true,
    allocated: true,
    managerPhase: "allocate",
  },
  {
    short: "Execute",
    phase: "Model execution",
    title: model => `各 Layer 通过所属 Group 定位 KV / State storage`,
    description: model => `${model.name} 的 attention metadata 携带 group-aware block table。Full Attention 写入 K/V page；MLA 写入 latent cache；MambaSpec 对应 recurrent state。`,
    source: () => "vllm/v1/worker/gpu_model_runner.py → execute_model()",
    calls: ["SchedulerOutput.block_table", "GPUModelRunner.execute_model(...) ", "AttentionMetadata / Mamba state", "backend writes cache storage"],
    activeCall: 3,
    formulaLabel: "地址映射",
    formula: () => "layer → group_id → block_id → tensor bucket → storage offset",
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
    request: true,
    allocated: true,
    execute: true,
  },
  {
    short: "Free / LRU",
    phase: "Request complete",
    title: () => "按 Group 释放引用并保留可复用前缀",
    description: () => "请求结束后，各 group 中的 Block 都要释放引用。无 hash 的 Block prepend 到队首；带 group-aware hash 的 Block append 到队尾，形成 LRU 顺序。预分配 Tensor 保持不变。",
    source: () => "vllm/v1/core/block_pool.py → free_blocks()",
    calls: ["kv_cache_manager.free(request)", "each group: ref_cnt -= 1", "non-cached → queue.prepend_n(...) ", "cached → queue.append_n(...)"],
    activeCall: 3,
    formulaLabel: "回收策略",
    formula: ({ model }) => `${model.groups.length} groups release refs · LIFO(non-cached) + FIFO(cached)`,
    memoryFocus: "kv",
    tensors: true,
    poolReady: true,
    request: true,
    allocated: true,
    released: true,
  },
];

const dom = {
  phaseLabel: document.querySelector("#phaseLabel"), timeline: document.querySelector("#timeline"),
  stepRailScroll: document.querySelector("#stepRailScroll"), stepMeaningRail: document.querySelector("#stepMeaningRail"),
  prevButton: document.querySelector("#prevButton"), playButton: document.querySelector("#playButton"),
  playIcon: document.querySelector("#playIcon"), playLabel: document.querySelector("#playLabel"),
  nextButton: document.querySelector("#nextButton"), resetButton: document.querySelector("#resetButton"),
  modelSelect: document.querySelector("#modelSelect"), blockSizeInput: document.querySelector("#blockSizeInput"),
  maxTokensInput: document.querySelector("#maxTokensInput"), hitRateRange: document.querySelector("#hitRateRange"),
  hitRateValue: document.querySelector("#hitRateValue"),
  modelBadge: document.querySelector("#modelBadge"), modelSourceLink: document.querySelector("#modelSourceLink"),
  modelName: document.querySelector("#modelName"), modelRepo: document.querySelector("#modelRepo"),
  modelSummary: document.querySelector("#modelSummary"), configJson: document.querySelector("#configJson"),
  specList: document.querySelector("#specList"), groupList: document.querySelector("#groupList"),
  kvConfigCode: document.querySelector("#kvConfigCode"), configStages: document.querySelectorAll(".config-stage"),
  groupingAlgorithm: document.querySelector("#groupingAlgorithm"), groupingRouteBadge: document.querySelector("#groupingRouteBadge"),
  groupingRoute: document.querySelector("#groupingRoute"), groupingBuckets: document.querySelector("#groupingBuckets"),
  groupingSize: document.querySelector("#groupingSize"), groupingSplit: document.querySelector("#groupingSplit"),
  groupingOutcome: document.querySelector("#groupingOutcome"),
  layerMap: document.querySelector("#layerMap"), layerMapHint: document.querySelector("#layerMapHint"),
  groupLegend: document.querySelector("#groupLegend"), memoryBar: document.querySelector("#memoryBar"),
  resolvedLayout: document.querySelector("#resolvedLayout"), layoutGroupPages: document.querySelector("#layoutGroupPages"),
  backingStageTitle: document.querySelector("#backingStageTitle"), backingStageCaption: document.querySelector("#backingStageCaption"),
  backingFormula: document.querySelector("#backingFormula"), backingBlocks: document.querySelector("#backingBlocks"),
  tensorDescriptors: document.querySelector("#tensorDescriptors"), physicalBlockCaption: document.querySelector("#physicalBlockCaption"),
  physicalBlockContents: document.querySelector("#physicalBlockContents"), layoutNote: document.querySelector("#layoutNote"),
  layoutStages: document.querySelectorAll(".layout-stage"),
  memoryLegend: document.querySelector("#memoryLegend"), tensorField: document.querySelector("#tensorField"),
  callStack: document.querySelector("#callStack"), formulaLabel: document.querySelector("#formulaLabel"),
  formulaCode: document.querySelector("#formulaCode"), stepMetric: document.querySelector("#stepMetric"),
  floatingStep: document.querySelector("#floatingStep"),
  tokenTrack: document.querySelector("#tokenTrack"), requestMetric: document.querySelector("#requestMetric"),
  requestBlockTable: document.querySelector("#requestBlockTable"), blockGrid: document.querySelector("#blockGrid"),
  managerMetric: document.querySelector("#managerMetric"), managerFlow: document.querySelector("#managerFlow"), managerSummary: document.querySelector("#managerSummary"),
  poolMetric: document.querySelector("#poolMetric"), queueTrack: document.querySelector("#queueTrack"),
  queueHint: document.querySelector("#queueHint"), explanationIndex: document.querySelector("#explanationIndex"),
  stepExplanation: document.querySelector("#stepExplanation"),
  stepTitle: document.querySelector("#stepTitle"), stepDescription: document.querySelector("#stepDescription"),
  sourcePath: document.querySelector("#sourcePath"),
};

let currentStep = 0;
let autoplayTimer = null;
let lastRenderedStep = -1;
let blockSizeInputTimer = null;
let maxTokensInputTimer = null;

function getModel() { return window.MODEL_CATALOG[dom.modelSelect.value]; }
function getModelKind(model) { return model.key; }
function getBlockSize() {
  const value = Number(dom.blockSizeInput.value);
  const finiteValue = Number.isFinite(value) ? value : 16;
  return Math.min(4096, Math.max(16, Math.round(finiteValue / 16) * 16));
}
function getAlignedMaxTokens(blockSize, writeValue = false) {
  const value = Number(dom.maxTokensInput.value);
  const finiteValue = Number.isFinite(value) ? value : blockSize;
  const boundedValue = Math.min(4096, Math.max(blockSize, finiteValue));
  let alignedValue = Math.ceil(boundedValue / blockSize) * blockSize;
  if (alignedValue > 4096) alignedValue = Math.floor(4096 / blockSize) * blockSize;
  alignedValue = Math.max(blockSize, alignedValue);
  dom.maxTokensInput.min = String(blockSize);
  dom.maxTokensInput.step = String(blockSize);
  if (writeValue) dom.maxTokensInput.value = String(alignedValue);
  return alignedValue;
}
function formatInteger(value) { return new Intl.NumberFormat("zh-CN").format(value); }
function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "runtime-defined";
  if (bytes === 0) return "shared / 0 B";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(bytes >= 10 * 1024 ** 2 ? 1 : 2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(bytes >= 10 * 1024 ? 1 : 2)} KiB`;
  return `${Math.round(bytes)} B`;
}

function getCoreConfig(config) {
  const nested = [config.text_config, config.language_config].find(value => value && typeof value === "object" && !Array.isArray(value));
  return nested ? { ...config, ...nested } : config;
}

function getGroupPageBytes(group, blockSize) {
  if (Array.isArray(group.components)) {
    return group.components.reduce((total, component) => total + getComponentPageBytes(component, blockSize), 0);
  }
  if (typeof group.fixedPageBytes === "number") return group.fixedPageBytes;
  if (typeof group.fixedPageBytesPerLayer === "number") return group.fixedPageBytesPerLayer * group.effectiveLayers;
  const managerBlockSize = group.fixedBlockSize ?? blockSize;
  return managerBlockSize * group.bytesPerTokenPerLayer * group.effectiveLayers;
}

function getComponentPageBytes(component, blockSize) {
  if (typeof component.fixedPageBytes === "number") return component.fixedPageBytes;
  const managerBlockSize = component.fixedBlockSize ?? blockSize;
  return managerBlockSize * component.bytesPerTokenPerLayer * component.layers;
}

function getLayerLabel(group, slot) {
  const layerIndex = group.layerIndices?.[slot] ?? slot;
  return { label: `L${layerIndex}`, order: layerIndex };
}

function buildRawTensorPlan(model, groups, tensorPlans, numBlocks, backingSize, bytesPerBlock) {
  if (model.key === "deepseekV4") {
    return {
      mode: "packed",
      allocationCount: 1,
      tensorCount: tensorPlans.length,
      physicalPageCount: Math.max(...groups.map(group => group.effectiveLayers)),
      entries: tensorPlans.map(tensor => ({
        index: tensor.id,
        size: backingSize,
        owners: [`${tensor.name} × ${tensor.layers}`],
        offset: tensor.offset,
        color: tensor.color,
      })),
    };
  }

  if (model.key === "glm52") {
    const entries = [];
    let tensorIndex = 0;
    for (const component of groups[0].components) {
      const componentBytes = getComponentPageBytes(component, getBlockSize());
      const pageBytes = componentBytes / component.layers;
      for (let slot = 0; slot < component.layers; slot += 1) {
        const owner = component.name === "DSA MLA" ? `MLA L${slot}` : `Indexer cache ${slot + 1}`;
        entries.push({ index: tensorIndex, size: pageBytes * numBlocks, owners: [owner], color: groups[0].color });
        tensorIndex += 1;
      }
    }
    return {
      mode: "uniform-type-per-layer",
      allocationCount: entries.length,
      tensorCount: entries.length,
      physicalPageCount: entries.length,
      entries,
    };
  }

  const groupSize = Math.max(...groups.map(group => group.effectiveLayers));
  const entries = Array.from({ length: groupSize }, (_, slot) => {
    const owners = groups
      .filter(group => slot < group.effectiveLayers)
      .map(group => getLayerLabel(group, slot))
      .sort((a, b) => a.order - b.order)
      .map(layer => layer.label);
    return {
      index: slot,
      size: backingSize / groupSize,
      owners,
      color: groups[slot % groups.length].color,
    };
  });
  return {
    mode: groups.length > 1 ? "shared-across-groups" : "one-layer-per-tensor",
    allocationCount: entries.length,
    tensorCount: entries.length,
    physicalPageCount: entries.length,
    entries,
    bytesPerBlock,
  };
}

function computePlan(model, blockSize) {
  const groups = model.groups.map((group, index) => ({
    ...group,
    id: index,
    color: GROUP_COLORS[index % GROUP_COLORS.length],
    pageBytes: getGroupPageBytes(group, blockSize),
  }));
  const bytesPerBlock = Math.max(...groups.map(group => group.pageBytes));
  const numBlocks = bytesPerBlock > 0 ? Math.floor(KV_BUDGET_BYTES / bytesPerBlock) : 0;
  const backingSize = bytesPerBlock * numBlocks;
  const allocatedGroups = groups.filter(group => group.pageBytes > 0).length;
  const blockOuter = groups.length > 1 || model.forceBlockOuter === true;
  const resolvedLayout = blockOuter ? "BLHNC · block-outer" : "LBNHC · layer-outer";
  const tensorPlans = groups.flatMap(group => {
    const components = group.components ?? [{ name: group.name.replace(/^G\d+\s*·\s*/, ""), spec: group.spec, layers: group.effectiveLayers, pageBytes: group.pageBytes }];
    let byteOffset = 0;
    return components.map((component, componentIndex) => {
      const componentPageBytes = component.pageBytes ?? getComponentPageBytes(component, blockSize);
      const pagePerLayer = component.layers > 0 ? componentPageBytes / component.layers : 0;
      const tensor = {
        id: `${group.id}.${componentIndex}`,
        groupId: group.id,
        name: component.name,
        spec: component.spec,
        color: group.color,
        layers: component.layers,
        size: backingSize,
        pagePerLayer,
        layerStride: blockOuter ? pagePerLayer : pagePerLayer * numBlocks,
        blockStride: blockOuter ? bytesPerBlock : pagePerLayer,
        offset: blockOuter ? byteOffset : 0,
        shared: componentPageBytes === 0,
      };
      byteOffset += componentPageBytes;
      return tensor;
    });
  });
  const rawTensorPlan = buildRawTensorPlan(model, groups, tensorPlans, numBlocks, backingSize, bytesPerBlock);
  return { groups, bytesPerBlock, numBlocks, backingSize, allocatedGroups, tensorCount: rawTensorPlan.tensorCount, tensorPlans, rawTensorPlan, resolvedLayout, blockOuter };
}

function getScenario(plan) {
  const blockSize = getBlockSize();
  const maxTokens = getAlignedMaxTokens(blockSize, true);
  const requestedHitRate = Number(dom.hitRateRange.value);
  const totalBlocks = Math.ceil(maxTokens / blockSize);
  // The generic demo keeps prefix hits on complete hash-block boundaries.
  const maxHitBlocks = Math.max(0, Math.floor((maxTokens - 1) / blockSize));
  const hitBlocks = Math.min(maxHitBlocks, Math.floor((maxTokens * requestedHitRate / 100) / blockSize));
  const hitTokens = hitBlocks * blockSize;
  const effectiveHitRate = maxTokens > 0 ? (hitTokens / maxTokens) * 100 : 0;
  const scenario = {
    blockSize, maxTokens, requestedHitRate, totalBlocks, maxHitBlocks, hitBlocks,
    hitTokens, effectiveHitRate, newBlocks: Math.max(0, totalBlocks - hitBlocks),
    activeManagers: plan.allocatedGroups, poolCapacity: plan.numBlocks,
  };
  const managerPlan = buildManagerAllocations(plan, scenario);
  return { ...scenario, ...managerPlan };
}

function buildTimeline() {
  dom.timeline.innerHTML = steps.map((step, index) => `<button class="timeline-step" type="button" data-step="${index}" aria-label="跳转到第 ${index + 1} 步"><span>${String(index + 1).padStart(2, "0")}</span><b>${step.short}</b></button>`).join("");
  dom.stepMeaningRail.innerHTML = STEP_MEANINGS.map((meaning, index) => `<div class="step-meaning" data-meaning-step="${index}">${meaning}</div>`).join("");
  dom.timeline.addEventListener("click", event => {
    const button = event.target.closest("[data-step]");
    if (!button) return;
    stopAutoplay();
    currentStep = Number(button.dataset.step);
    render();
  });
}

function syntaxHighlightJson(value) {
  const escaped = JSON.stringify(value, null, 2).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return escaped.replace(/("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"\s*:)|("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*")|\b(-?\d+(?:\.\d+)?)\b/g, match => {
    if (match.endsWith(":")) return `<span class="json-key">${match}</span>`;
    if (match.startsWith('"')) return `<span class="json-string">${match}</span>`;
    return `<span class="json-number">${match}</span>`;
  });
}

function renderModelPipeline(model, plan, step) {
  dom.modelBadge.textContent = model.category;
  dom.modelSourceLink.href = model.pageUrl;
  dom.modelSourceLink.textContent = "Hugging Face config.json ↗";
  dom.modelName.textContent = model.name;
  dom.modelRepo.textContent = model.repo;
  dom.modelSummary.textContent = model.summary;
  dom.configJson.innerHTML = syntaxHighlightJson(model.config);
  dom.specList.innerHTML = model.specs.map((spec, index) => `<div class="spec-card" style="--spec-color:${GROUP_COLORS[index % GROUP_COLORS.length]}"><strong>${spec.type} × ${spec.count}</strong><span>${spec.detail}</span><small>${spec.source}</small></div>`).join("");
  dom.groupList.innerHTML = plan.groups.map(group => {
    const dots = Array.from({ length: Math.min(group.layers, 16) }, () => `<span class="group-layer-dot"></span>`).join("");
    const more = group.layers > 16 ? `<span class="group-layer-more">+${group.layers - 16}</span>` : "";
    const estimate = group.estimate ? `<span class="estimate-mark"> · estimate</span>` : "";
    const modelLayers = group.modelLayers ?? group.layers;
    const countLabel = modelLayers === group.layers
      ? `${group.layers} cache entries / model layers`
      : `${group.layers} cache entries · covers ${modelLayers} model layers`;
    return `<div class="group-card" style="--group-color:${group.color}"><div class="group-card-head"><strong>${group.name}</strong><span class="group-page">${formatBytes(group.pageBytes)}</span></div><p>${countLabel}</p><p>${group.detail}${estimate}</p><div class="group-layers" aria-label="${group.layers} cache entries">${dots}${more}</div></div>`;
  }).join("");
  dom.kvConfigCode.textContent = [
    "KVCacheConfig(", `  layout="${model.layout}",`, `  block_size=${getBlockSize()},`,
    `  bytes_per_block=max(groups)=${formatBytes(plan.bytesPerBlock)},`, `  num_blocks≈${formatInteger(plan.numBlocks)},`, "  kv_cache_groups=(",
    ...plan.groups.map(group => `    G${group.id}(${group.spec}, cache_entries=${group.layers}, model_layers=${group.modelLayers ?? group.layers}, page=${formatBytes(group.pageBytes)}),`),
    "  ),", plan.rawTensorPlan.mode === "packed"
      ? "  kv_cache_tensors=one per unique byte_offset,"
      : `  kv_cache_tensors=${plan.tensorCount},`,
    `  backing_size=${formatBytes(plan.backingSize)},`, ")",
  ].join("\n");
  dom.configStages.forEach(node => node.classList.toggle("is-active", node.dataset.configStage === step.configStage));
  renderGroupingAlgorithm(model, plan, getBlockSize(), step);
  renderLayerMap(model, plan);
  renderTensorLayout(plan, step);
}

function renderGroupingAlgorithm(model, plan, blockSize, step) {
  const modelKind = getModelKind(model);
  const bucketMarkup = model.specs.map((spec, index) => `<div class="bucket-chip" style="--bucket-color:${GROUP_COLORS[index % GROUP_COLORS.length]}"><span>${spec.type}</span><b>×${spec.count}</b></div>`).join("");
  const splitMarkup = plan.groups.map(group => {
    const layerText = Array.isArray(group.layerIndices)
      ? group.layerIndices.map(index => `L${index}`).join(", ")
      : `${group.layers} cache entries / ${group.modelLayers ?? group.layers} model layers`;
    return `<div class="split-row" style="--group-color:${group.color}"><b>G${group.id}</b><span>${layerText}${group.paddingLayers ? ` <em class="padding-mark">+ ${group.paddingLayers} padding</em>` : ""}</span></div>`;
  }).join("");

  dom.groupingAlgorithm.classList.toggle("is-active", step.configStage === "group");
  dom.groupingBuckets.innerHTML = bucketMarkup;
  dom.groupingSplit.innerHTML = splitMarkup;
  dom.groupingRouteBadge.classList.remove("is-called");

  if (modelKind === "mamba") {
    const fullRawPage = blockSize * 2048;
    const mambaPage = 196608;
    const commonPage = Math.max(fullRawPage, mambaPage);
    const unifiedFullBlockSize = commonPage / 2048;
    dom.groupingRouteBadge.textContent = "CALLED";
    dom.groupingRouteBadge.classList.add("is-called");
    dom.groupingRoute.innerHTML = `<p>raw page：Full=${formatBytes(fullRawPage)}；Mamba=${formatBytes(mambaPage)}</p><code>unify_page_size → ${formatBytes(commonPage)}<br>Full block_size: ${blockSize} → ${formatInteger(unifiedFullBlockSize)}</code>`;
    dom.groupingSize.innerHTML = `<p><code>min_num_layers = 10<br>max_num_layers = 30</code></p><p><code>30 &lt; 10 × 1.5 → false</code></p><code>group_size = 10</code>`;
    dom.groupingOutcome.textContent = `作用结果：Full 桶生成 1 组，Mamba 桶通过 layers[i::3] 生成 3 组；4 个 Group 都是 10 layers × ${formatBytes(commonPage)} = ${formatBytes(plan.bytesPerBlock)}。因此 bytes_per_block 取 ${formatBytes(plan.bytesPerBlock)}，而不是把 40 层或 4 个 group 相加。`;
    return;
  }

  if (modelKind === "deepseekV4") {
    dom.groupingRouteBadge.textContent = "SPECIALIZED";
    dom.groupingRouteBadge.classList.add("is-called");
    dom.groupingRoute.innerHTML = `<p>检测到不同 page size 的 SlidingWindowMLASpec</p><code>group_and_unify_kv_cache_specs()</code>`;
    dom.groupingSize.innerHTML = `<p>MLA family 先合并为 UniformTypeKVCacheSpecs。</p><code>G0: main + compressed attention + indexer</code>`;
    dom.groupingOutcome.textContent = `本地 packed 结果：G0 在一个 manager block 内累加 4 个 MLA spec bucket；G1/G2 分别保存 block_size=4/8 的 compressor state。三个 group 从同一 backing block 的 byte 0 overlay，但同一 group 内的 Tensor bucket 使用递增 offset。`;
    return;
  }

  if (modelKind === "glm52") {
    dom.groupingRouteBadge.textContent = "UNIFORM TYPE";
    dom.groupingRouteBadge.classList.add("is-called");
    dom.groupingRoute.innerHTML = `<p>${model.specs.map(spec => `${spec.count} ${spec.type}`).join(" + ")}</p><code>UniformTypeKVCacheSpecs.from_specs()</code>`;
    dom.groupingSize.innerHTML = `<p>57 个 skip_topk layer 不上报 indexer spec。</p><code>one scheduler group · multiple Tensor buckets</code>`;
    dom.groupingOutcome.textContent = `本地 runtime 路径生成一个 G0，而不是 MLA/indexer/shared 三个 group。随后 get_kv_cache_config_from_groups() 命中单 UniformType 特例：78 个 MLA cache layer 与 21 个 indexer cache layer 各自创建 KVCacheTensor，共 99 个 raw tensors；57 个 skip_topk layer 不创建 indexer cache。`;
    return;
  }

  const routeByModel = {
    gqa: ["BYPASSED", "is_kv_cache_spec_uniform = true", "_get_kv_cache_groups_uniform_spec() 直接返回一个 group"],
    mla: ["BYPASSED", "is_kv_cache_spec_uniform = true", "_get_kv_cache_groups_uniform_spec() 直接返回一个 group"],
  };
  const [badge, gate, route] = routeByModel[modelKind] ?? ["BYPASSED", "other get_kv_cache_groups() branch", "当前模型未进入 uniform-page 分组函数"];
  dom.groupingRouteBadge.textContent = badge;
  dom.groupingRoute.innerHTML = `<p>${gate}</p><code>${route}</code>`;
  dom.groupingSize.innerHTML = `<p>当前分支在此之前已经返回。</p><code>group_size heuristic 未执行</code>`;
  dom.groupingOutcome.textContent = `当前模型不调用 _get_kv_cache_groups_uniform_page_size()；右侧仍展示该模型最终采用的 ${plan.groups.length} 个教学 group，避免把所有模型误画成同一种分组算法。`;
}

function renderTensorLayout(plan, step) {
  const storage = plan.rawTensorPlan;
  dom.resolvedLayout.textContent = storage.mode === "packed"
    ? `1 packed backing · ${storage.physicalPageCount} page slots`
    : `${storage.allocationCount} raw tensors · ${storage.physicalPageCount} pages / block`;
  dom.layoutGroupPages.innerHTML = plan.groups.map(group => {
    const width = plan.bytesPerBlock > 0 ? (group.pageBytes / plan.bytesPerBlock) * 100 : 0;
    return `<div class="layout-page-row${group.pageBytes === 0 ? " is-shared" : ""}" style="--group-color:${group.color}">
      <div class="layout-page-label"><span>G${group.id}</span><span>${formatBytes(group.pageBytes)}</span></div>
      <div class="layout-page-track"><div class="layout-page-fill" style="width:${width}%">${group.pageBytes > 0 ? `${Math.round(width)}%` : ""}</div></div>
    </div>`;
  }).join("");
  if (storage.mode === "packed") {
    dom.tensorDescriptors.innerHTML = plan.tensorPlans.map(tensor => `<div class="tensor-descriptor" style="--group-color:${tensor.color}">
      <strong>packed region · G${tensor.groupId} · ${tensor.name}</strong>
      <code>cache layers=${tensor.layers}\nblock_stride=${formatBytes(plan.bytesPerBlock)} · offset=${formatBytes(tensor.offset)}</code>
    </div>`).join("");
    dom.backingStageTitle.textContent = "One packed raw int8 backing";
    dom.backingStageCaption.textContent = "所有 packed regions alias 同一次 torch.zeros；offset 只是在每个 block stride 内划分区域。";
    dom.backingFormula.textContent = `1 × torch.zeros(${formatBytes(plan.backingSize)}, int8)\n${formatInteger(plan.numBlocks)} blocks × ${formatBytes(plan.bytesPerBlock)} stride`;
    dom.backingBlocks.innerHTML = `<div class="backing-block raw-allocation"><span>Raw backing 0</span><strong>${formatBytes(plan.backingSize)}</strong><small>${storage.entries.length} region buckets alias this storage</small></div>`;
  } else {
    const maxOwners = Math.max(...storage.entries.map(entry => entry.owners.length));
    const descriptorGroups = storage.mode === "uniform-type-per-layer"
      ? plan.groups[0].components.map(component => `<div class="tensor-descriptor" style="--group-color:${plan.groups[0].color}"><strong>KVCacheTensor × ${component.layers} · ${component.name}</strong><code>shared_by=1 cache layer each\none torch.zeros per KVCacheTensor</code></div>`).join("")
      : `<div class="tensor-descriptor" style="--group-color:${plan.groups[0].color}"><strong>KVCacheTensor × ${storage.tensorCount}</strong><code>shared_by≤${maxOwners} layer name(s)\nsize each=${formatBytes(storage.entries[0].size)}</code></div>`;
    dom.tensorDescriptors.innerHTML = descriptorGroups;
    dom.backingStageTitle.textContent = `${storage.allocationCount} physical raw int8 tensors`;
    dom.backingStageCaption.textContent = "当前本地实现对每个 KVCacheTensor 分别执行 torch.zeros；并非始终只有一个 raw buffer。";
    dom.backingFormula.textContent = `${storage.allocationCount} × torch.zeros(...)\ntotal=${formatBytes(plan.backingSize)} · num_blocks=${formatInteger(plan.numBlocks)}`;
    const samples = storage.entries.length <= 12 ? storage.entries : storage.entries.slice(0, 3);
    dom.backingBlocks.innerHTML = samples.map(entry => `<div class="backing-block raw-allocation"><span>Raw Tensor ${entry.index}</span><strong>${formatBytes(entry.size)}</strong><small>shared_by=${entry.owners.length}</small></div>`).join("")
      + (storage.entries.length > samples.length ? `<div class="backing-block raw-allocation is-more"><span>…</span><strong>+${storage.entries.length - samples.length}</strong><small>more allocations</small></div>` : "");
  }

  const visibleEntries = storage.entries.length <= 12
    ? storage.entries.map(entry => ({ type: "entry", entry }))
    : [
        ...storage.entries.slice(0, 6).map(entry => ({ type: "entry", entry })),
        { type: "more", count: storage.entries.length - 8 },
        ...storage.entries.slice(-2).map(entry => ({ type: "entry", entry })),
      ];
  dom.physicalBlockCaption.textContent = storage.mode === "packed"
    ? `取 block b 的 ${formatBytes(plan.bytesPerBlock)} stride：里面按 offset 排列 ${storage.physicalPageCount} 个 cache page slots。`
    : `取同一个 block ID=b：${storage.allocationCount} 个 raw tensors 各贡献一页，共 ${storage.physicalPageCount} 个 layer pages。`;
  dom.physicalBlockContents.innerHTML = `<div class="physical-block-summary"><strong>physical block b</strong><span>${storage.physicalPageCount} layer page${storage.physicalPageCount === 1 ? "" : "s"}</span></div>`
    + visibleEntries.map(item => {
      if (item.type === "more") return `<div class="physical-storage-more">… 中间 ${item.count} 个 raw tensors …</div>`;
      const entry = item.entry;
      const address = storage.mode === "packed" ? `backing[b] + ${formatBytes(entry.offset)}` : `Raw Tensor ${entry.index} · page[b]`;
      const shared = entry.owners.length > 1 ? " 共享" : "";
      return `<div class="physical-storage-line" style="--group-color:${entry.color}"><code>${address}</code><span>→</span><strong>${entry.owners.join("、")}${shared}</strong></div>`;
    }).join("");
  dom.layoutNote.textContent = storage.mode === "packed"
    ? "本地代码对应：_get_kv_cache_config_packed() 生成带 offset/block_stride 的 KVCacheTensor；_allocate_kv_cache() 只分配一次 packed_backing。这里直接展示 physical block 内的 region，而不再画抽象 Layer view。"
    : "本地代码对应：get_kv_cache_config_from_groups() 用 shared_by 把同一 raw tensor 绑定给一个或多个 cache layer；_allocate_kv_cache() 为每个 KVCacheTensor 分配存储。physical block b 就是所有 raw tensors 的 page[b] 合集。";
  const layoutOrder = ["pages", "descriptors", "backing", "views"];
  const activeLayoutIndex = layoutOrder.indexOf(step.layoutStage);
  dom.layoutStages.forEach(node => {
    const nodeIndex = layoutOrder.indexOf(node.dataset.layoutStage);
    node.classList.toggle("is-active", nodeIndex === activeLayoutIndex);
    node.classList.toggle("is-complete", activeLayoutIndex >= 0 && nodeIndex < activeLayoutIndex);
  });
}

function layerBelongsToGroup(model, groupIndex, layerIndex) {
  const explicitLayers = model.groups[groupIndex]?.layerIndices;
  if (Array.isArray(explicitLayers)) return explicitLayers.includes(layerIndex);
  if (model.groups.length === 1) return groupIndex === 0;
  if (["gqa", "mla"].includes(model.key)) return groupIndex === 0;
  if (model.key === "deepseekV4") {
    if (groupIndex === 0) return true;
    if (groupIndex === 1) return layerIndex >= 2 && layerIndex % 2 === 0;
    return groupIndex === 2 && layerIndex >= 3 && layerIndex % 2 === 1;
  }
  if (model.key === "glm52") {
    return groupIndex === 0;
  }
  return false;
}

function renderLayerMap(model, plan) {
  const config = getCoreConfig(model.config);
  const numLayers = Math.max(1, Number(config.num_hidden_layers ?? config.num_layers ?? config.n_layer ?? 1));
  dom.layerMapHint.textContent = `${numLayers} layers · 一层可出现在多个 group lane`;
  dom.layerMap.innerHTML = plan.groups.map(group => {
    const cells = Array.from({ length: numLayers }, (_, layerIndex) => {
      const active = layerBelongsToGroup(model, group.id, layerIndex);
      return `<span class="layer-cell${active ? " is-member" : ""}" style="--group-color:${group.color}" title="layer ${layerIndex} · ${active ? `G${group.id}` : "not in group"}"></span>`;
    }).join("");
    return `<div class="layer-map-row"><span class="layer-row-label" style="--group-color:${group.color}">G${group.id}</span><div class="layer-map-cells" style="--layer-columns:${numLayers}">${cells}</div></div>`;
  }).join("");
  dom.groupLegend.innerHTML = plan.groups.map(group => `<span class="group-legend-item"><span class="group-legend-swatch" style="--group-color:${group.color}"></span>G${group.id} ${group.spec} · ${group.layers} entries / ${group.modelLayers ?? group.layers} model layers</span>`).join("");
}

function renderMemory(step) {
  dom.memoryBar.innerHTML = MEMORY_PARTS.map(part => {
    const muted = step.memoryFocus && step.memoryFocus !== part.key ? " is-muted" : "";
    return `<div class="memory-segment ${part.key}${muted}" style="flex-basis:${(part.gib / 80) * 100}%"><div><strong>${part.label}</strong><span>${part.gib.toFixed(0)} GiB</span></div></div>`;
  }).join("");
  dom.memoryLegend.innerHTML = MEMORY_PARTS.map(part => `<span class="legend-item"><span class="legend-swatch" style="--swatch:${part.color}"></span>${part.label}</span>`).join("");
}

function renderTensors(step, plan) {
  if (!step.tensors) {
    dom.tensorField.innerHTML = `<div class="empty-state"><span class="empty-icon">◇</span><span>等待 KVCacheConfig</span></div>`;
    return;
  }
  const storage = plan.rawTensorPlan;
  const sampleEntries = storage.entries.length <= 12 ? storage.entries : storage.entries.slice(0, 5);
  const tensorCards = sampleEntries.map((entry, index) => `<div class="tensor-page" style="--tensor-color:${entry.color};animation-delay:${index * 35}ms">
    <strong>${storage.mode === "packed" ? `packed offset ${formatBytes(entry.offset)}` : `Raw Tensor ${entry.index}`}</strong>
    <span>page[b] → ${entry.owners.join("、")}<br>${entry.owners.length > 1 ? `shared_by=${entry.owners.length}` : "one cache layer"}</span>
  </div>`).join("");
  const omittedCount = storage.entries.length - sampleEntries.length;
  const omittedCard = omittedCount > 0
    ? `<div class="tensor-page is-more"><strong>… +${omittedCount}</strong><span>其余 raw tensors 已折叠<br>完整映射见 Physical block b</span></div>`
    : "";
  const allocationTitle = storage.mode === "packed" ? "one packed raw backing" : `${storage.allocationCount} physical raw tensors`;
  const allocationDetail = storage.mode === "packed" ? "torch.zeros once · regions use offset" : "one torch.zeros per KVCacheTensor";
  dom.tensorField.innerHTML = `<div class="raw-buffer-card"><strong>${allocationTitle}</strong><span>${formatBytes(plan.backingSize)} total<br>${allocationDetail}</span></div>${tensorCards}${omittedCard}`;
}

function renderCalls(step, context) {
  const calls = typeof step.calls === "function" ? step.calls(context.model, context) : step.calls;
  dom.callStack.innerHTML = calls.map((call, index) => `<li class="${index < step.activeCall ? "is-complete" : index === step.activeCall ? "is-active" : ""}">${call}</li>`).join("");
}

function managerNameForGroup(group) {
  if (group.pageBytes === 0) return "Shared binding";
  if (group.spec.includes("Mamba")) return "MambaManager";
  if (group.spec.includes("SlidingWindow") || group.spec.includes("ChunkedLocal")) return "SlidingWindowManager";
  return "FullAttentionManager";
}

function managerLookupNote(managerName) {
  if (managerName === "MambaManager") return "查找最新的对齐 recurrent-state checkpoint";
  if (managerName === "SlidingWindowManager") return "按本地窗口保留可达 suffix blocks";
  return "查找从 token 0 开始连续命中的 hash blocks";
}

function buildManagerAllocations(plan, scenario) {
  const rows = plan.groups.filter(group => group.pageBytes > 0).map(group => {
    const managerName = managerNameForGroup(group);
    const managerBlockSize = group.fixedBlockSize ?? scenario.blockSize;
    const requiredBlocks = Math.ceil(scenario.maxTokens / managerBlockSize);
    const maxManagerHitBlocks = Math.max(0, Math.floor((scenario.maxTokens - 1) / managerBlockSize));
    const reconciledHitBlocks = Math.min(maxManagerHitBlocks, Math.floor(scenario.hitTokens / managerBlockSize));
    const rawHitBlocks = Math.min(maxManagerHitBlocks, reconciledHitBlocks + (plan.allocatedGroups > 1 ? group.id % 2 : 0));
    const rawHitTokens = rawHitBlocks * managerBlockSize;
    const heldBlocks = reconciledHitBlocks;
    const newBlocks = Math.max(requiredBlocks - heldBlocks, 0);
    // Prefix-hit blocks with ref_cnt=0 are eviction candidates in the free queue;
    // touching them removes them from that queue, so they count against capacity.
    const evictableHitBlocks = reconciledHitBlocks;
    const cowBlocks = 0;
    const capacityCost = newBlocks + evictableHitBlocks + cowBlocks;
    return {
      group, managerName, managerBlockSize, requiredBlocks, rawHitBlocks,
      rawHitTokens, reconciledHitBlocks, heldBlocks, newBlocks,
      evictableHitBlocks, cowBlocks, capacityCost, hitStart: 0, newStart: 0,
    };
  });

  let cursor = 0;
  rows.forEach(row => { row.hitStart = cursor; cursor += row.reconciledHitBlocks; });
  rows.forEach(row => { row.newStart = cursor; cursor += row.newBlocks; });
  const totalHitPhysicalBlocks = rows.reduce((sum, row) => sum + row.reconciledHitBlocks, 0);
  const totalNewPhysicalBlocks = rows.reduce((sum, row) => sum + row.newBlocks, 0);
  const capacityCost = rows.reduce((sum, row) => sum + row.capacityCost, 0);
  return {
    managerAllocations: rows,
    totalHitPhysicalBlocks,
    totalNewPhysicalBlocks,
    capacityCost,
    fits: capacityCost <= scenario.poolCapacity,
  };
}

function blockRangeMarkup(start, count, state) {
  if (count <= 0) return `<span class="muted">none</span>`;
  const visible = Math.min(count, 3);
  const items = Array.from({ length: visible }, (_, index) => `<span class="table-block is-${state}">B${start + index} · ${state}</span>`).join("");
  return `${items}${count > visible ? `<span class="table-block">+${count - visible} blocks</span>` : ""}`;
}

function getPoolState(step, scenario) {
  if (!step.poolReady) return { blocks: [], queue: [], freeCount: 0 };
  const firstManager = scenario.managerAllocations[0];
  const hitSampleCount = firstManager ? Math.min(4, firstManager.reconciledHitBlocks) : 0;
  const newSampleCount = firstManager && step.allocated && scenario.fits ? Math.min(4, firstManager.newBlocks) : 0;
  const blocks = [];
  for (let index = 0; index < hitSampleCount; index += 1) {
    blocks.push({ id: firstManager.hitStart + index, state: step.released ? "cached" : step.allocated ? "hit" : "cached", ref: step.allocated && !step.released ? 1 : 0, hash: true, moving: false });
  }
  for (let index = 0; index < newSampleCount; index += 1) {
    blocks.push({ id: firstManager.newStart + index, state: step.released ? "cached" : "allocated", ref: step.released ? 0 : 1, hash: step.released, moving: currentStep === 9 });
  }
  let freeId = Math.max(0, scenario.poolCapacity - SAMPLE_BLOCK_COUNT);
  while (blocks.length < SAMPLE_BLOCK_COUNT) {
    blocks.push({ id: freeId, state: step.allocated && !scenario.fits ? "blocked" : "free", ref: 0, hash: false, moving: false });
    freeId += 1;
  }
  const freeCount = step.allocated && scenario.fits && !step.released
    ? scenario.poolCapacity - scenario.capacityCost
    : scenario.poolCapacity;
  const queue = blocks.filter(block => block.ref === 0);
  return { blocks, queue, freeCount };
}

function renderRequest(step, scenario, plan) {
  dom.hitRateValue.textContent = String(scenario.requestedHitRate);
  if (!step.request) {
    dom.tokenTrack.innerHTML = "";
    dom.requestMetric.textContent = "尚未进入";
    dom.requestBlockTable.innerHTML = `<span class="muted">等待请求进入 Scheduler</span>`;
    return;
  }
  const allocatedVisible = step.allocated && scenario.fits;
  const visibleTokens = Math.min(128, scenario.maxTokens);
  dom.tokenTrack.innerHTML = Array.from({ length: visibleTokens }, (_, index) => {
    const representedToken = Math.floor(index * scenario.maxTokens / visibleTokens);
    return `<span class="token ${representedToken < scenario.hitTokens ? "is-hit" : allocatedVisible ? "is-new" : "is-pending"}" style="animation-delay:${Math.min(index * 3, 150)}ms" title="token≈${representedToken}" aria-hidden="true"></span>`;
  }).join("");
  dom.requestMetric.textContent = `${formatInteger(scenario.maxTokens)} max tokens · ${scenario.totalBlocks} scheduler blocks · hit ${scenario.effectiveHitRate.toFixed(1)}%`;
  dom.requestBlockTable.innerHTML = scenario.managerAllocations.map(row => {
    const hitItems = blockRangeMarkup(row.hitStart, row.reconciledHitBlocks, "hit");
    const newItems = allocatedVisible
      ? blockRangeMarkup(row.newStart, row.newBlocks, "new")
      : row.newBlocks > 0 ? `<span class="table-block">${row.newBlocks} pending</span>` : `<span class="muted">no new block</span>`;
    return `<div class="request-group-row" style="--group-color:${row.group.color}"><span class="request-group-label">G${row.group.id}</span><div>${hitItems}${newItems}</div></div>`;
  }).join("");
}

function renderManagers(step, scenario) {
  if (!step.request) {
    dom.managerMetric.textContent = "尚未进入";
    dom.managerFlow.innerHTML = `<span class="muted">等待请求进入 Scheduler</span>`;
    dom.managerSummary.textContent = "";
    return;
  }
  dom.managerMetric.textContent = `${scenario.managerAllocations.length} managers · effective hit ${scenario.effectiveHitRate.toFixed(1)}%`;
  dom.managerFlow.innerHTML = scenario.managerAllocations.map(row => {
    const lookupActive = step.managerPhase === "lookup" ? " is-active" : "";
    const checkActive = step.managerPhase === "check" ? " is-active" : "";
    const allocateActive = step.managerPhase === "allocate" ? " is-active" : "";
    const allocated = step.allocated && scenario.fits
      ? `B${row.newStart}… · ${row.newBlocks} blocks`
      : scenario.fits ? `${row.newBlocks} blocks pending` : "blocked: return None";
    return `<div class="manager-row" style="--group-color:${row.group.color}">
      <div class="manager-cell"><strong>G${row.group.id} · ${row.managerName}</strong><span>${row.group.spec}<br>manager block_size=${row.managerBlockSize}</span></div>
      <div class="manager-cell${lookupActive}"><strong>find_longest_cache_hit</strong><span>${managerLookupNote(row.managerName)}</span><code>raw=${row.rawHitBlocks} blocks/${row.rawHitTokens} tokens\nreconciled=${row.reconciledHitBlocks} blocks</code></div>
      <div class="manager-cell${checkActive}"><strong>get_num_blocks_to_allocate</strong><span>required − held + evictable-hit + CoW</span><code>${row.requiredBlocks} − ${row.heldBlocks} + ${row.evictableHitBlocks} + ${row.cowBlocks} = ${row.capacityCost}</code></div>
      <div class="manager-cell${allocateActive}"><strong>allocate_new_blocks</strong><span>${allocated}</span><code>get_new_blocks(${row.newBlocks})\npopleft_n → ref_cnt 0→1</code></div>
    </div>`;
  }).join("");
  if (step.managerPhase === "lookup") {
    dom.managerSummary.textContent = `Hybrid 协调：各 spec group 可以先得到不同 raw hit，Coordinator 取共同 token 边界并在需要时重新迭代；当前最终命中 ${scenario.hitTokens} tokens。此阶段只查 hash，还没有 touch。`;
  } else if (step.managerPhase === "check") {
    dom.managerSummary.textContent = `容量预测：Σ manager cost = ${scenario.capacityCost}；其中 new=${scenario.totalNewPhysicalBlocks}，ref_cnt=0 的 hit/evictable=${scenario.totalHitPhysicalBlocks}。与共享 BlockPool 的 ${formatInteger(scenario.poolCapacity)} 个 free IDs 比较 → ${scenario.fits ? "可分配" : "返回 None"}。`;
  } else {
    dom.managerSummary.textContent = scenario.fits
      ? `两阶段提交：先对所有 group 的本地命中块执行 touch（从 free queue 移除并 ref_cnt++），再逐 manager 调用 allocate_new_blocks()。各行获得不同物理 block IDs，返回 tuple[list[Block], ...]。`
      : `BlockPool 容量不足：allocate_slots() 在修改请求 block table 之前返回 None。`;
  }
}

function renderPool(step, scenario, plan) {
  const { blocks, queue, freeCount } = getPoolState(step, scenario);
  if (!step.poolReady) {
    dom.blockGrid.innerHTML = `<div class="empty-state"><span class="empty-icon">◇</span><span>等待 Scheduler KVCacheConfig</span></div>`;
    dom.queueTrack.innerHTML = "";
    dom.poolMetric.textContent = "未初始化";
    return;
  }
  const stripes = plan.groups.map(group => `<i style="--stripe:${group.color}"></i>`).join("");
  dom.blockGrid.innerHTML = blocks.map(block => {
    const detail = block.ref ? `ref=${block.ref}` : block.hash ? "ref=0 · hash" : "ref=0";
    return `<div class="block is-${block.state}${block.moving ? " is-moving" : ""}" aria-label="Block ${block.id}, ${block.state}, ${detail}"><div class="block-group-stripes">${stripes}</div><strong>B${block.id}</strong><span>${detail} · groups=${plan.groups.length}</span></div>`;
  }).join("");
  dom.queueTrack.innerHTML = queue.map(block => `<span class="queue-block${block.hash ? " is-cached" : ""}">B${block.id}</span>`).join("");
  dom.poolMetric.textContent = `${formatInteger(freeCount)} / ${formatInteger(scenario.poolCapacity)} free · showing ${SAMPLE_BLOCK_COUNT} samples`;
  dom.queueHint.textContent = step.released ? "reuse order →" : "popleft →";
}

function resolveStepValue(value, context) {
  return typeof value === "function" ? value(context.model, context) : value;
}

function render() {
  const model = getModel();
  const blockSize = getBlockSize();
  const plan = computePlan(model, blockSize);
  const scenario = getScenario(plan);
  const step = steps[currentStep];
  const context = { model, scenario, plan };
  let activeTimelineNode = null;
  document.querySelectorAll(".timeline-step").forEach((node, index) => {
    node.classList.toggle("is-active", index === currentStep);
    node.classList.toggle("is-complete", index < currentStep);
    node.setAttribute("aria-current", index === currentStep ? "step" : "false");
    if (index === currentStep) activeTimelineNode = node;
  });
  document.querySelectorAll("[data-meaning-step]").forEach((node, index) => {
    node.classList.toggle("is-active", index === currentStep);
    node.classList.toggle("is-complete", index < currentStep);
  });
  if (activeTimelineNode) {
    const targetLeft = activeTimelineNode.offsetLeft - (dom.stepRailScroll.clientWidth - activeTimelineNode.offsetWidth) / 2;
    dom.stepRailScroll.scrollTo({ left: Math.max(0, targetLeft), behavior: "smooth" });
  }
  dom.hitRateValue.textContent = String(scenario.requestedHitRate);
  dom.phaseLabel.textContent = step.phase;
  dom.stepMetric.textContent = `${String(currentStep + 1).padStart(2, "0")} / ${steps.length}`;
  dom.floatingStep.textContent = `${String(currentStep + 1).padStart(2, "0")} / ${steps.length}`;
  dom.formulaLabel.textContent = step.formulaLabel;
  dom.formulaCode.textContent = typeof step.formula === "function" ? step.formula(context) : step.formula;
  dom.explanationIndex.textContent = String(currentStep + 1).padStart(2, "0");
  dom.stepTitle.textContent = resolveStepValue(step.title, context);
  dom.stepDescription.textContent = resolveStepValue(step.description, context);
  dom.sourcePath.textContent = resolveStepValue(step.source, context);
  if (lastRenderedStep !== currentStep && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    dom.stepExplanation.animate(
      [{ opacity: 0.55, transform: "translateX(12px)" }, { opacity: 1, transform: "translateX(0)" }],
      { duration: 190, easing: "cubic-bezier(.2,.8,.2,1)" },
    );
  }
  lastRenderedStep = currentStep;
  dom.prevButton.disabled = currentStep === 0;
  dom.nextButton.disabled = currentStep === steps.length - 1;
  renderModelPipeline(model, plan, step);
  renderMemory(step);
  renderTensors(step, plan);
  renderCalls(step, context);
  renderRequest(step, scenario, plan);
  renderManagers(step, scenario);
  renderPool(step, scenario, plan);
}

function stopAutoplay() {
  if (autoplayTimer) window.clearInterval(autoplayTimer);
  autoplayTimer = null;
  dom.playIcon.textContent = "▶";
  dom.playLabel.textContent = "自动播放";
}

function toggleAutoplay() {
  if (autoplayTimer) { stopAutoplay(); return; }
  if (currentStep === steps.length - 1) currentStep = 0;
  dom.playIcon.textContent = "Ⅱ";
  dom.playLabel.textContent = "暂停";
  render();
  autoplayTimer = window.setInterval(() => {
    if (currentStep === steps.length - 1) { stopAutoplay(); return; }
    currentStep += 1;
    render();
  }, 1800);
}

dom.prevButton.addEventListener("click", () => { stopAutoplay(); currentStep = Math.max(0, currentStep - 1); render(); });
dom.nextButton.addEventListener("click", () => { stopAutoplay(); currentStep = Math.min(steps.length - 1, currentStep + 1); render(); });
dom.playButton.addEventListener("click", toggleAutoplay);
dom.resetButton.addEventListener("click", () => {
  stopAutoplay(); currentStep = 0; dom.modelSelect.value = "gqa"; dom.blockSizeInput.value = "16"; dom.maxTokensInput.value = "256"; dom.hitRateRange.value = "50"; render();
});
dom.modelSelect.addEventListener("change", () => { stopAutoplay(); currentStep = 0; render(); });
dom.hitRateRange.addEventListener("input", () => { stopAutoplay(); render(); });
function applyBlockSizeInput() {
  stopAutoplay();
  if (blockSizeInputTimer) window.clearTimeout(blockSizeInputTimer);
  blockSizeInputTimer = null;
  dom.blockSizeInput.value = String(getBlockSize());
  getAlignedMaxTokens(getBlockSize(), true);
  render();
}
dom.blockSizeInput.addEventListener("input", () => {
  stopAutoplay();
  if (blockSizeInputTimer) window.clearTimeout(blockSizeInputTimer);
  blockSizeInputTimer = window.setTimeout(applyBlockSizeInput, 300);
});
dom.blockSizeInput.addEventListener("change", applyBlockSizeInput);
function applyMaxTokensInput() {
  stopAutoplay();
  if (maxTokensInputTimer) window.clearTimeout(maxTokensInputTimer);
  maxTokensInputTimer = null;
  getAlignedMaxTokens(getBlockSize(), true);
  render();
}
dom.maxTokensInput.addEventListener("input", () => {
  stopAutoplay();
  if (maxTokensInputTimer) window.clearTimeout(maxTokensInputTimer);
  maxTokensInputTimer = window.setTimeout(applyMaxTokensInput, 300);
});
dom.maxTokensInput.addEventListener("change", applyMaxTokensInput);
document.addEventListener("keydown", event => {
  if (["INPUT", "SELECT", "BUTTON"].includes(document.activeElement.tagName)) return;
  if (event.key === "ArrowLeft") { stopAutoplay(); currentStep = Math.max(0, currentStep - 1); render(); }
  if (event.key === "ArrowRight") { stopAutoplay(); currentStep = Math.min(steps.length - 1, currentStep + 1); render(); }
  if (event.key === " ") { event.preventDefault(); toggleAutoplay(); }
});

buildTimeline();
render();
