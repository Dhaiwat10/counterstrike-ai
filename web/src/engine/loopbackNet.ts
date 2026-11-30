/**
 * Zero-latency in-memory loopback network connecting two browser Xash3D WASM instances:
 *   - hostNet (127.0.0.1:27015): human player + listen server
 *   - botNet  (127.0.0.2:27016): AI bot client
 */
import { Net, type Packet } from "xash3d-fwgs";

export interface LoopbackPair {
  hostNet: Net;
  botNet: Net;
}

export function createLoopbackPair(): LoopbackPair {
  let hostNet!: Net;
  let botNet!: Net;

  hostNet = new Net(
    {
      sendto(pkt: Packet) {
        // Copy packet bytes because Emscripten HEAPU8 subarray is transient
        const copy = new Int8Array(pkt.data.length);
        copy.set(pkt.data);
        botNet.incoming.enqueue({
          data: copy,
          ip: [127, 0, 0, 1],
          port: 27015,
        });
      },
    },
    { maxPackets: 512, hostname: "host", hostID: 1 }
  );

  botNet = new Net(
    {
      sendto(pkt: Packet) {
        const copy = new Int8Array(pkt.data.length);
        copy.set(pkt.data);
        hostNet.incoming.enqueue({
          data: copy,
          ip: [127, 0, 0, 2],
          port: 27016,
        });
      },
    },
    { maxPackets: 512, hostname: "bot", hostID: 2 }
  );

  return { hostNet, botNet };
}
