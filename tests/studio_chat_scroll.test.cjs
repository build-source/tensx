const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require.resolve('../engine/crates/tensx-cli/src/studio_ui/js/01_chat_scroll.js'), 'utf8');

function setup() {
  function element() {
    const listeners = {};
    return {
      addEventListener(name, fn) { listeners[name] = fn; },
      emit(name, event = {}) { listeners[name]?.(event); },
    };
  }
  const scroller = Object.assign(element(), { scrollTop: 0, scrollHeight: 1000, clientHeight: 200 });
  let top = 0;
  Object.defineProperty(scroller, 'scrollTop', {
    get: () => top,
    set: value => { top = Math.max(0, Math.min(value, scroller.scrollHeight - scroller.clientHeight)); },
  });
  const button = Object.assign(element(), { hidden: true });
  const context = { chatScroll: scroller, document: { getElementById: () => button } };
  vm.runInNewContext(source + '\nthis.controller = chatScrollController;', context);
  return { scroller, button, controller: context.controller };
}

test('acompanha a geração até o leitor subir e permite voltar pela seta', () => {
  const { scroller: s, button, controller: c } = setup();
  c.jump();
  s.scrollHeight += 100;
  c.follow();
  assert.equal(s.scrollTop, 900);
  s.emit('wheel', { deltaY: -50 });
  s.scrollTop = 400;
  s.emit('scroll');
  assert.equal(button.hidden, false);
  s.scrollHeight += 300;
  c.follow();
  assert.equal(s.scrollTop, 400);
  button.emit('click');
  assert.equal(s.scrollTop, 1200);
  assert.equal(button.hidden, true);
  s.scrollHeight += 50;
  c.follow();
  assert.equal(s.scrollTop, 1250);
});

test('toque e teclado pausam o acompanhamento e chegar ao fim retoma', () => {
  const { scroller: s, button, controller: c } = setup();
  c.jump();
  s.emit('touchstart', { touches: [{ clientY: 100 }] });
  s.emit('touchmove', { touches: [{ clientY: 130 }] });
  s.scrollTop = 500;
  s.emit('scroll');
  c.follow();
  assert.equal(s.scrollTop, 500);
  s.scrollTop = 800;
  s.emit('scroll');
  assert.equal(button.hidden, true);
  s.emit('keydown', { key: 'PageUp' });
  s.scrollTop = 300;
  s.emit('scroll');
  c.follow();
  assert.equal(s.scrollTop, 300);
});

test('renderizações preservam a leitura na mesma conversa e seguem ao trocar', () => {
  const { scroller: s, controller: c } = setup();
  c.afterRender('a', 0);
  s.scrollTop = 250;
  s.emit('scroll');
  s.scrollTop = 0;
  c.afterRender('a', 250);
  assert.equal(s.scrollTop, 250);
  c.afterRender('b', 250);
  assert.equal(s.scrollTop, 800);
});
