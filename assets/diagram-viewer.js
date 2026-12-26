(() => {
  const article = document.querySelector('article.md-typeset');
  if (!article) return;

  const dialog = document.createElement('dialog');
  dialog.className = 'diagram-dialog';
  dialog.setAttribute('aria-label', '图示查看器');
  dialog.innerHTML = `
    <div class="diagram-frame"><div class="diagram-toolbar">
      <button type="button" data-action="out" aria-label="缩小">−</button>
      <output aria-live="polite"></output>
      <button type="button" data-action="in" aria-label="放大">+</button>
      <button type="button" data-action="fit">适应宽度</button>
      <button type="button" data-action="full">全屏</button>
      <button type="button" data-action="close" autofocus>关闭</button>
    </div>
    <div class="diagram-stage" tabindex="0" aria-label="图示，可拖拽或使用方向键滚动">
      <div class="diagram-canvas"></div>
    </div></div>`;
  document.body.append(dialog);
  const frame = dialog.querySelector('.diagram-frame');
  const stage = dialog.querySelector('.diagram-stage');
  const canvas = dialog.querySelector('.diagram-canvas');
  const output = dialog.querySelector('output');
  const full = dialog.querySelector('[data-action="full"]');
  let zoom = 1;
  let restore;
  let drag;

  function scale(next, x = stage.clientWidth / 2, y = stage.clientHeight / 2) {
    const ratio = next / zoom;
    const left = (stage.scrollLeft + x) * ratio - x;
    const top = (stage.scrollTop + y) * ratio - y;
    zoom = next;
    canvas.style.zoom = zoom;
    output.value = Math.round(zoom * 100) + '%';
    stage.scrollTo(left, top);
  }

  function fit() {
    scale(Math.min(1, stage.clientWidth / canvas.offsetWidth), 0, 0);
    stage.scrollTo(0, 0);
  }

  function open(figure, trigger) {
    const image = figure.matches('img');
    const width = image ? figure.naturalWidth || figure.width
      : Math.max(figure.getBoundingClientRect().width,
        figure.closest('.sequence') ? 1120 : 800);
    if (image) {
      canvas.append(figure.cloneNode());
      restore = () => trigger.focus();
    } else {
      // Material renders Mermaid inside a closed shadow root. Move the rendered
      // host intact so its SVG styles and bindings stay with it.
      const placeholder = document.createElement('div');
      placeholder.style.height = figure.offsetHeight + 'px';
      figure.replaceWith(placeholder);
      canvas.append(figure);
      restore = () => {
        placeholder.replaceWith(figure);
        trigger.focus();
      };
    }
    canvas.style.width = width + 'px';
    dialog.showModal();
    fit();
  }

  function enhance() {
    for (const figure of article.querySelectorAll('.diagram-scroll, img')) {
      if (figure.dataset.diagramViewer) continue;
      const image = figure.matches('img');
      if (image && (!figure.alt.trim() || figure.closest('a') &&
          figure.closest('a').href !== figure.src)) continue;
      figure.dataset.diagramViewer = 'true';
      const button = document.createElement('button');
      button.className = 'diagram-open';
      button.type = 'button';
      button.textContent = '放大图示';
      if (image) {
        button.setAttribute('aria-label', '放大图示：' + figure.alt);
        (figure.closest('a') || figure).after(button);
      } else figure.before(button);
      button.addEventListener('click', () => {
        const rendered = image ? figure : figure.querySelector('div.mermaid');
        if (rendered) open(rendered, button);
      });
      if (image) figure.addEventListener('click', event => {
        event.preventDefault();
        open(figure, button);
      });
      else figure.addEventListener('click', event => {
        const rendered = event.target.closest('div.mermaid');
        if (rendered) open(rendered, button);
      });
    }
  }

  async function toggleFullscreen() {
    if (document.fullscreenElement === frame) {
      await document.exitFullscreen();
    } else if (dialog.classList.contains('diagram-expanded')) {
      dialog.classList.remove('diagram-expanded');
    } else {
      try { await frame.requestFullscreen(); }
      catch { dialog.classList.add('diagram-expanded'); }
    }
    updateFullscreen();
  }

  function updateFullscreen() {
    const expanded = document.fullscreenElement === frame ||
      dialog.classList.contains('diagram-expanded');
    full.textContent = expanded ? '退出全屏' : '全屏';
    full.setAttribute('aria-pressed', String(expanded));
  }

  function adjust(factor, x, y) {
    scale(Math.max(0.05, Math.min(5, zoom * factor)), x, y);
  }

  dialog.querySelector('.diagram-toolbar').addEventListener('click', event => {
    switch (event.target.dataset.action) {
      case 'out': adjust(1 / 1.25); break;
      case 'in': adjust(1.25); break;
      case 'fit': fit(); break;
      case 'full': toggleFullscreen(); break;
      case 'close': dialog.close(); break;
    }
  });
  document.addEventListener('fullscreenchange', updateFullscreen);
  dialog.addEventListener('close', () => {
    if (document.fullscreenElement === frame) document.exitFullscreen();
    dialog.classList.remove('diagram-expanded');
    updateFullscreen();
    restore();
    canvas.replaceChildren();
  });
  stage.addEventListener('wheel', event => {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    const rect = stage.getBoundingClientRect();
    adjust(event.deltaY < 0 ? 1.15 : 1 / 1.15, event.clientX - rect.left, event.clientY - rect.top);
  }, { passive: false });
  stage.addEventListener('pointerdown', event => {
    if (event.pointerType === 'touch' || event.button !== 0 ||
        event.clientX >= stage.getBoundingClientRect().left + stage.clientWidth ||
        event.clientY >= stage.getBoundingClientRect().top + stage.clientHeight) return;
    drag = { x: event.clientX + stage.scrollLeft, y: event.clientY + stage.scrollTop };
    stage.setPointerCapture(event.pointerId);
    stage.classList.add('dragging');
  });
  stage.addEventListener('pointermove', event => {
    if (drag) stage.scrollTo(drag.x - event.clientX, drag.y - event.clientY);
  });
  stage.addEventListener('lostpointercapture', () => {
    drag = null;
    stage.classList.remove('dragging');
  });
  enhance();
})();
