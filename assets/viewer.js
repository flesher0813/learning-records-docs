(() => {
  const panel = document.querySelector('.viewer');
  if (!panel) return;
  const button = panel.querySelector('button');
  function update() {
    const active = document.fullscreenElement === panel || panel.classList.contains('expanded');
    button.textContent = active ? '退出全屏' : '全屏展示';
    button.setAttribute('aria-pressed', String(active));
  }
  document.addEventListener('fullscreenchange', update);
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      panel.classList.remove('expanded');
      update();
    }
  });
  button.addEventListener('click', async () => {
    if (document.fullscreenElement === panel) await document.exitFullscreen();
    else if (!panel.classList.contains('expanded')) {
      try { await panel.requestFullscreen(); }
      catch { panel.classList.add('expanded'); }
    } else panel.classList.remove('expanded');
    update();
  });
})();
