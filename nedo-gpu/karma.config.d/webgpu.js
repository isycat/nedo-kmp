// The GPU tests need WebGPU, which headless Chrome offers only when asked. Where the machine has no GPU it computes on
// the processor (SwiftShader), which is slow and correct.
config.set({
    browsers: ["ChromeHeadlessWebGpu"],
    customLaunchers: {
        ChromeHeadlessWebGpu: {
            base: "ChromeHeadless",
            flags: ["--no-sandbox", "--enable-unsafe-webgpu"],
        },
    },
});

// A test that solves cloth takes longer than Mocha's two seconds, above all where the processor stands in for a GPU:
// there a time step takes four to five seconds. Twenty minutes are enough for the longest of them.
config.client = config.client || {};
config.client.mocha = Object.assign(config.client.mocha || {}, { timeout: 1200000 });
config.browserNoActivityTimeout = 1200000;
