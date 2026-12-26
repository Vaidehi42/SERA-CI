/*
 * AudioWorklet: buffers mono microphone samples and forwards them in chunks
 * (1024 frames) to the main thread instead of posting every 128-frame block.
 */
const CHUNK = 1024;
class PCMForwarder extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Float32Array(CHUNK);
    this._n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) {
      let i = 0;
      while (i < ch.length) {
        const take = Math.min(ch.length - i, CHUNK - this._n);
        this._buf.set(ch.subarray(i, i + take), this._n);
        this._n += take;
        i += take;
        if (this._n === CHUNK) {
          this.port.postMessage(this._buf.slice());
          this._n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('pcm-forwarder', PCMForwarder);
