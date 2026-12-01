import { Xash3D } from "xash3d-fwgs";
import { mountAssetsIntoFS, type UnzippedFiles } from "./assets/assetLoader";

export interface BotFrameAPI {
  canvas: HTMLCanvasElement;
  bootBot: (
    files: UnzippedFiles,
    net: any,
    res: [number, number],
    onPrint?: (txt: string) => void
  ) => Promise<Xash3D>;
}

const canvas = document.getElementById("canvas") as HTMLCanvasElement;

// The AI's engine is driven by console commands, never by the mouse. Left alone, it asks the browser for the mouse
// lock like any game window, and then the player's clicks on the page go to this hidden frame and do nothing.
Element.prototype.requestPointerLock = function () {
  return Promise.resolve();
} as typeof Element.prototype.requestPointerLock;

async function bootBot(
  files: UnzippedFiles,
  net: any,
  res: [number, number],
  onPrint?: (txt: string) => void
): Promise<Xash3D> {
  canvas.width = res[0];
  canvas.height = res[1];
  canvas.style.width = `${res[0]}px`;
  canvas.style.height = `${res[1]}px`;
  canvas.getContext("webgl2", {
    preserveDrawingBuffer: true,
    alpha: false,
    depth: true,
    stencil: true,
    antialias: false,
  });

  const xash = new Xash3D({
    canvas,
    renderer: "gles3compat",
    arguments: ["-windowed", "-game", "cstrike", "-dev", "1", "-nosound", "-width", String(res[0]), "-height", String(res[1])],
    filesMap: {
      "dlls/cs_emscripten_wasm32.wasm": "/engine/dlls/cs_emscripten_wasm32.wasm",
    },
    dynamicLibraries: ["dlls/cs_emscripten_wasm32.wasm"],
    libraries: {
      xash: "/engine/xash.wasm",
      filesystem: "/engine/filesystem_stdio.wasm",
      menu: "/engine/cl_dlls/menu_emscripten_wasm32.wasm",
      client: "/engine/cl_dlls/client_emscripten_wasm32.wasm",
      server: "/engine/dlls/cs_emscripten_wasm32.wasm",
      render: {
        gles3compat: "/engine/libref_webgl2.wasm",
        gl4es: "/engine/libref_webgl2.wasm",
        soft: "/engine/libref_soft.wasm",
      },
    },
    module: {
      print: (txt: string) => onPrint?.(txt),
      printErr: (txt: string) => onPrint?.(txt),
    },
  });
  xash.net = net;
  await xash.init();
  mountAssetsIntoFS(xash.em!.FS, files, "/rodir");
  xash.em!.FS.chdir("/rodir");
  const ready = xash.waitLog("Time to first frame", undefined, 20000);
  xash.main();
  await ready;
  return xash;
}

(window as any).__botFrameAPI = { canvas, bootBot } satisfies BotFrameAPI;
