#pragma once

// 來自 processed/delta_scale.npy
#define DELTA_SCALE     11.0000f   // ← 替換成你剛才 print 出來的實際值

// TFLite Micro Arena 大小（先設 60KB，調試後再縮減）
#define TENSOR_ARENA_KB 80

// 感測器相關
#define SENSOR_COUNT    16
#define FRAME_COLS      4
#define FRAME_ROWS      4

// 滾動緩衝區（20幀原始 → 19個差分幀）
#define BUFFER_FRAMES   20
#define DELTA_FRAMES    19

// 5窗口投票
#define VOTE_WINDOW     5
#define VOTE_THRESHOLD  3   // ≥3票才判定為滑動
