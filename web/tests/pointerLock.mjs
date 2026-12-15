// Even headless Chrome can confine the desktop cursor on Windows.
// Exercise the game's async capture events without taking the user's mouse.
export function simulatePointerLock() {
  let target = null;
  Object.defineProperty(document, "pointerLockElement", { get: () => target });
  function change(next) {
    if (target === next) return;
    target = next;
    setTimeout(() => document.dispatchEvent(new Event("pointerlockchange")), 0);
  }
  Element.prototype.requestPointerLock = async function () { change(this); };
  document.exitPointerLock = () => change(null);
}
