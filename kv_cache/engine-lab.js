const $ = id => document.getElementById(id);
const embedded = self !== top;
const modes = ['schedule','cache','ucm'];
const initial = new URLSearchParams(embedded ? parent.location.search : location.search).get('mode');
let mode = modes.includes(initial) ? initial : 'schedule';
const defaults = {n:48,p:16,h:32,t:37,b:8,stride:256,layer:3,ready:1,round:1};
let v = {...defaults}, step = 0, timer;
const stages = {
  schedule:['入队','查前缀','选批次','执行','更新'],
  cache:['位置','查表','偏移','地址'],
  ucm:['查询','计划','传输','就绪']
};
function settings(){
  const range = (id,name,min,max,inc=1) =>
    `<label>${name}<output id="o-${id}">${v[id]}</output><input type="range" id="${id}" min="${min}" max="${max}" step="${inc}" value="${v[id]}"></label>`;
  const select = (id,name,items) =>
    `<label>${name}<select id="${id}">${items.map(x=>`<option ${x===v[id]?'selected':''}>${x}</option>`).join('')}</select></label>`;
  $('settings').innerHTML = range('n','请求长度',16,96,8)+select('p','块 / 页大小',[4,8,16])+
    range('h','命中前缀',0,v.n-v.p,v.p)+
    (mode==='schedule'?range('b','每轮可用预算',4,32,4)+range('round','观察轮次',1,Math.ceil((v.n-v.h)/v.b)):
     mode==='cache'?range('t','第几个 token',1,v.n)+select('stride','每槽字节数',[64,128,256,512]):
     range('layer','目标层（从 1 起）',1,8)+range('ready','已就绪层数',0,8));
}
function stop(){
  clearInterval(timer);
  timer=null;
  $('play').textContent='▶ 播放';
}
function startOver(){
  stop();
  step=0;
  v.round=Math.min(v.round,Math.ceil((v.n-v.h)/v.b));
  settings();
  draw();
}
$('settings').oninput = e=>{
  stop();
  v[e.target.id]=Number(e.target.value);
  v.h=Math.min(v.n-v.p,Math.floor(v.h/v.p)*v.p);
  v.t=Math.min(v.n,v.t);
  v.round=Math.min(v.round,Math.ceil((v.n-v.h)/v.b));
  if($('round')) $('round').max=Math.ceil((v.n-v.h)/v.b);
  $('h').max=v.n-v.p;
  $('h').step=v.p;
  if($('t')) $('t').max=v.n;
  for(const k in v) if($('o-'+k)){
    $(k).value=v[k];
    $('o-'+k).textContent=v[k];
  }
  draw();
};
function jump(i){
  step=i;
  draw();
}
function lane(name,steps,more){
  const [result,desc]=steps[step];
  const nodes=stages[mode].map((label,i)=>
    `<button data-step="${i}" class="${i===step?'now':i<step?'past':''}" aria-current="${step===i?'step':'false'}">${label}</button>`).join('');
  return `<section class="lane"><h2>${name}</h2><div class="stages">${nodes}</div><div class="result"><b>${result}</b>${desc}</div><p>${more}</p></section>`;
}
function schedule(){
  const {n,b,round}=v, h=v.h+(round-1)*b, work=n-h, take=Math.min(work,b), left=work-take;
  $('hint').textContent='单请求教学模型 · 已扣除其他请求占用，允许分块，设备空间充足。两列使用相同预算，不模拟抢占、混合批次或真实耗时。';
  return lane('vLLM V1',[
    [round===1?'waiting → Scheduler':'继续分块',round===1?'已有运行请求先消耗预算，B 等待准入。':'B 已在 running 中，继续追踪未完成位置。'],
    [n+' − '+h+' = '+work,'扣除原始命中和此前各轮已算位置。'],
    ['min('+work+', '+b+') = '+take,'检查可用块与 token 预算，生成 SchedulerOutput。'],
    ['计算 '+take+' 个位置','Executor 将调度结果交给 Worker。'],
    [(h+take)+' / '+n+' 已计算',left?'本轮结束，剩余 '+left+' 个输入位置进入后续轮次。':'本轮完成预填充，可以产生首 token。']
  ],'观察点 · 请求已计算位置与本轮 token 配额。')+
  lane('SGLang SRT',[
    [round===1?'waiting_queue':'继续分块',round===1?'B 进入候选队列，Scheduler 尝试构造新批次。':'沿用分块状态，继续处理剩余输入。'],
    ['已有 '+h+' 个位置','本轮开始时，待扩展长度为 '+work+'。'],
    ['extend = '+take,'PrefillAdder 按剩余输入预算接纳本轮分块。'],
    ['写入 '+take+' 个槽位','准备扩展批次并由 TpModelWorker 执行。'],
    [left?'仍需 '+left+' 个位置':'预填充完成',left?'保留分块状态，后续继续扩展。':'若请求仍需生成，后续并入运行批次。']
  ],'观察点 · 前缀匹配结果、准入和批次状态。');
}
function cache(){
  const {p,t,stride}=v, pos=t-1, block=Math.floor(pos/p), offset=pos%p;
  const ids=[7,19,42];
  const id=ids[block]??(50+block*3);
  const slot=id*p+offset, bytes=slot*stride;
  $('hint').textContent='点击上方任意 token 重新定位。假设单层、单个连续分量、紧密排布，两个池刻意使用对应编号。字节偏移相对于各自基址，实际模型还要核对布局和 stride。';
  return lane('vLLM · 块表',[
    ['位置 '+pos,'第 '+t+' 个 token，位置从 0 开始。'],
    ['blockTable['+block+'] = '+id,'逻辑块号 = floor('+pos+' / '+p+')，从该组块表读出物理块。'],
    ['块内偏移 '+offset,pos+' mod '+p+' = '+offset+'，物理槽位 = '+id+' × '+p+' + '+offset+'。'],
    ['base + '+bytes+' B','('+id+' × '+p+' + '+offset+') × '+stride+' 字节。']
  ],'示例块表 · [7, 19, 42, …]，逻辑块按需映射。')+
  lane('SGLang · 请求映射',[
    ['位置 '+pos,'先找到当前请求在 ReqToTokenPool 的行。'],
    ['location = '+slot,'req_to_token[请求行, '+pos+'] 直接返回设备槽位。'],
    ['槽位 '+slot,'从对应层的 KV 池选择该槽位，不需要重新查询前缀树。'],
    ['base + '+bytes+' B',slot+' × '+stride+' 字节。']
  ],'示例请求行 · 第 '+(block+1)+' 页映射到槽位 '+id*p+'–'+((id+1)*p-1)+'。');
}
function ucm(){
  const {h,p,ready,layer,n}=v, pages=h/p;
  const isReady=ready>=layer;
  $('hint').textContent='只模拟读取 · 设备与 Host 初始未命中，命中量来自外存。假设读窗口与分配成功。就绪层数表示从第 1 层连续完成的设备回载进度，三列共用同一快照，不代表传输速度。';
  const paths=[
    ['vLLM · Connector','调度端查询外部可复用长度。','下发 metadata','指定目标块，传递给 Worker。','Worker 加载','按层填充目标 KV 块。','逐层 Connector 示例'],
    ['SGLang · HiCache','检查 L3 可恢复前缀。','预取到 Host','按等待策略确认可恢复页并申请设备空间。','Host → 设备','把主机页回载到设备池。','普通 Host Cache · PP=1'],
    ['SGLang · Linker','Wrapper 查询外部页。','准备读窗口','核对对象片段和各 rank 的目标地址。','Store Worker','向本地设备传输并发布层就绪信号。','Store Adapter 路径']
  ];
  return paths.map(([name,lookup,plan,a,load,b,note])=>lane(name,h?[
    ['命中 '+pages+' 页',lookup],
    [plan,a],
    [load,b+' 已完成 '+ready+' / 8 层。'],
    [isReady?'第 '+layer+' 层可读':'等待第 '+layer+' 层',isReady?'本层可复用前 '+h+' 个位置，仍需计算 '+(n-h)+' 个。':'外存已命中，但所需层尚未回载完成。']
  ]:[
    ['未命中',lookup],['跳过计划','没有可恢复的外部页。'],['无需传输','当前请求无需回载。'],['计算 '+n+' 个位置','从头执行预填充。']
  ],note)).join('');
}
function draw(){
  const {n,h,p,t}=v, cacheMode=mode==='cache';
  const last=stages[mode].length-1;
  document.querySelectorAll('[data-mode]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.mode===mode));
  if(embedded){
    const open=parent.document.querySelector('.viewer .controls a');
    if(open)open.search='?mode='+mode;
  }
  $('article').href=(location.protocol==='file:'?'../comparison/README.md#':'../comparison/index.html#')+mode;
  $('summary').textContent='请求 B · '+n+' tokens';
  $('focus').textContent=cacheMode?'第 '+t+' 个 · '+(t<=h?'复用':'新分配'):
    mode==='schedule'?'按固定预算需 '+Math.ceil((n-h)/v.b)+' 轮预填充':'外部命中 '+h/p+' 页';
  const done=mode==='schedule'?Math.min(n,h+(v.round-1)*v.b):h;
  const end=mode==='schedule'&&step>=2?Math.min(n,done+v.b):done;
  $('cells').innerHTML=Array.from({length:n},(_,i)=>{
    const cls=[i<h?'hit':'',i&&i%p===0?'boundary':'',cacheMode&&i===t-1?'picked':''].join(' ');
    return cacheMode?`<button class="${cls}" data-token="${i+1}" title="第 ${i+1} 个 token" aria-label="第 ${i+1} 个 token"></button>`:`<span style="flex:1;border-radius:3px;background:${i<h?'#a9e0d7':i<done?'#7199cc':i<end?'#ffcf72':'#dce5ed'}" class="${cls}"></span>`;
  }).join('');
  $('legend').textContent='青色 · '+(mode==='ucm'?'外存':'设备')+'命中 '+h+(done>h?'　 蓝色 · 此前已算 '+(done-h):'')+(end>done?'　 黄色 · 本轮 '+(end-done):'')+'　 灰色 · 待算 '+(n-end)+'　 每组 '+p+' 个 token';
  $('lanes').innerHTML=({schedule,cache,ucm})[mode]();
  $('progress').textContent=(step+1)+' / '+(last+1)+' · '+stages[mode][step];
  $('prev').disabled=step===0;
  $('next').disabled=step===last;
  if(step===last)stop();
}
document.onclick=e=>{
  const d=e.target.dataset;
  if(d.mode){
    mode=d.mode;
    const page=embedded?parent:window;
    if(location.protocol!=='file:') page.history.replaceState(page.history.state,'','?mode='+mode);
    startOver();
  }
  if(d.step!==undefined){stop();jump(+d.step)}
  if(d.token){stop();v.t=+d.token;settings();draw()}
};
$('next').onclick=()=>{stop();jump(step+1)};
$('prev').onclick=()=>{stop();jump(step-1)};
$('restart').onclick=startOver;
$('reset').onclick=()=>{v={...defaults};startOver()};
$('play').onclick=()=>{
  if(timer)return stop();
  if(step===stages[mode].length-1)jump(0);
  $('play').textContent='暂停';
  timer=setInterval(()=>jump(step+1),1800);
};
if(!embedded){
  $('full').style.display='block';
  $('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
  document.onfullscreenchange=()=>$('full').textContent=document.fullscreenElement?'退出全屏':'全屏展示';
}
startOver();
