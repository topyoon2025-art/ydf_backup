#pragma once
// A single call to GpuInit() removes the one-time start-up cost that
// would otherwise hit the first CUDA kernel or library call.

void GpuInit(int device_id = 0);   // change default if you like

