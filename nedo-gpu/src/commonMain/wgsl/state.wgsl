// What lies where in the optimizer's state, in numbers. First the logarithm of the step scale along x, y and z, and at
// STARTED what it was when this proposal began. At POOLED the sum of all states the network ended with, WIDTH numbers in the
// fixed point of pool_now.wgsl. At PARTS four numbers for each workgroup of describe.wgsl.
const STARTED: u32 = 4u;
const POOLED: u32 = 8u;
const PARTS: u32 = POOLED + WIDTH;
