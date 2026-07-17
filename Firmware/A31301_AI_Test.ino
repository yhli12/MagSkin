/*
 * Press_Detector_Pipeline.ino v3.3
 * ═══════════════════════════════════════════════════════
 * 16 × 磁力感測器陣列（4×4 Grid）雙核流水線壓力 / 滑動偵測
 *
 * ── 硬件配置 ──────────────────────────────────────────
 *   感測器 : 16 個，I2C 地址 0x10~0x1F，@1 MHz
 *   主循環 : Core 1，固定 100 Hz（10 ms / 幀）
 *   推理任務: Core 0，FreeRTOS Task，與 Core 1 並行
 *
 * ── 數據流（Core 1 每幀）────────────────────────────
 *   SENSE   I2C Burst 讀取 → 極性補償 → 去偏移 → 突波濾波
 *           輸出：sX[16] / sY[16] / sZ[16]（各軸保留方向符號）
 *
 *   STATE   計算各感測器 3D 向量模 √(X²+Y²+Z²)，統計活躍數量
 *           ST_IDLE   : 無接觸（active == 0）
 *           ST_SINGLE : 局部接觸（0 < active < LARGE_PRESS_MIN）
 *           ST_LARGE  : 大面積按壓（active ≥ 9，連續 3 幀確認）
 *
 *   BUF     ST_LARGE 期間將 X/Y/Z 各軸存入滾動緩衝區
 *           gRingBuf[WINDOW_SIZE=15][16][3]，環形覆蓋最舊幀
 *           緩衝區首次填滿後，每幀向 Core 0 提交一次推理任務
 *
 *   VOTE    接收 Core 0 推理結果，三重門檻過濾後進入投票窗：
 *             (1) gState == ST_LARGE
 *             (2) 結果尚未被消費（one-result-one-vote）
 *             (3) 結果年齡 ≤ INFER_MAX_AGE_FRAMES（2 幀 / 20 ms）
 *           VOTE_WINDOW 個結果多數決 → 最終滑動 / 靜止判定
 *
 *   OUTPUT  每幀序列化輸出至 Serial（500000 baud）
 *           LAT,<frame>,<state>,<s0x>,<s0y>,<s0z>,...,<infer_prob>,<vote>
 *
 * ── 推理管線（Core 0）──────────────────────────────
 *   輸入  : gRingBuf 快照 → 87-channel 特徵張量 (1, 4, 4, 87)
 *   特徵  : X/Y/Z 原始幀各 15 幀，per-sample minmax → [0, 1]
 *           X/Y/Z 差分幀各 14 幀，global scale → [0, 1]（0.5 = 靜止）
 *   通道  : [ 0:15) X原始  [15:30) Y原始  [30:45) Z原始
 *           [45:59) X差分  [59:73) Y差分  [73:87) Z差分
 *   輸出  : float ∈ [0,1]，> 0.5 = 滑動，≤ 0.5 = 靜止
 *
 * ── Session 隔離 ────────────────────────────────────
 *   進入 ST_LARGE → gSessionId++，重置 buffer / vote 填充標記
 *   離開 ST_LARGE → resetVotes() + 清空推理 queue + 作廢快取結果
 * ═══════════════════════════════════════════════════════
 */

#include <Wire.h>
#include "model_f32.h"
#include "config.h"
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

// ─── I2C 腳位 ──────────────────────────────────────────
#define I2C_SDA 4
#define I2C_SCL 5
#define I2C_FREQ_HZ 1000000

// ─── 感測器暫存器 ──────────────────────────────────────
#define REG_BURST_START 0x28
#define N_SENSOR        16
#define BURST_BYTES     6

static const uint8_t SENSOR_ADDR[N_SENSOR] = {
    0x10,0x11,0x12,0x13, 0x14,0x15,0x16,0x17,
    0x18,0x19,0x1A,0x1B, 0x1C,0x1D,0x1E,0x1F
};
static const bool INVERTED[N_SENSOR] = {
    false,true,false,false, true,false,false,true,
    false,false,true,false, false,false,false,false
};

// ─── 狀態機 ────────────────────────────────────────────
#define SENSOR_ACTIVE_MAG 10
#define LARGE_PRESS_MIN   9
#define ONSET_CONFIRM     3

typedef enum { ST_IDLE, ST_SINGLE, ST_LARGE } PressState;
static PressState gState      = ST_IDLE;
static int        gConsecLarge = 0;

// ─── 突波濾波器 ────────────────────────────────────────
#define SPIKE_DELTA  250
#define RETURN_DELTA 120

struct SpikeFilter {
    float pending[3], prev[3], committed[3];
    bool  hasPending, prevValid;
    SpikeFilter() : hasPending(false), prevValid(false) {
        memset(pending,   0, 12);
        memset(prev,      0, 12);
        memset(committed, 0, 12);
    }
};
static SpikeFilter gSpike[N_SENSOR];

// ─── 滾動緩衝區 ────────────────────────────────────────
#define WINDOW_SIZE 15

// [WINDOW_SIZE][N_SENSOR][3]：依序存 X / Y / Z 三軸，保留各自方向符號
static float gRingBuf[WINDOW_SIZE][N_SENSOR][3];
static int   gBufHead  = 0;
static int   gBufCount = 0;

// ─── TFLite Micro ──────────────────────────────────────
static uint8_t                   gArena[TENSOR_ARENA_KB * 1024];
static tflite::MicroInterpreter *gInterp = nullptr;
static TfLiteTensor             *gIn     = nullptr, *gOut = nullptr;

// ─── 投票 ──────────────────────────────────────────────
static uint8_t gVoteQ[VOTE_WINDOW] = {};
static int     gVoteHead = 0;
static int     gVoteFill = 0;

// ─── 標定 ──────────────────────────────────────────────
static float gCalib[N_SENSOR][3] = {};

// ─── 幀計數 / Session ─────────────────────────────────
static uint32_t gFrame      = 0;
static uint32_t gSessionId  = 0;
static bool     gFillLogged = false;

// ─── 推理任務通信 ──────────────────────────────────────
typedef struct {
    uint32_t src_frame;              // 任務提交時的幀號，用於新鮮度驗證
    float    ring[WINDOW_SIZE][N_SENSOR][3]; // [幀][感測器][X/Y/Z]
} InferJob;

typedef struct {
    uint32_t src_frame;
    float    infer_prob;
} InferResult;

static QueueHandle_t gInferReqQ        = nullptr;
static QueueHandle_t gInferRspQ        = nullptr;
static TaskHandle_t  gInferTaskHandle  = nullptr;

static InferResult gLatestInfer      = {0, -1.0f};
static bool        gLatestInferValid = false;

#define INFER_REQ_Q_LEN 2
#define INFER_RSP_Q_LEN 4

// ─── 推理結果新鮮度上限 ──────────────────────────────
// 實測最大推理延遲 7800 μs，幀週期 10000 μs。
// 結果通常在 age=1 幀內返回；設為 2 幀保留裕量，超齡丟棄。
#define INFER_MAX_AGE_FRAMES 2U

// ─── 推理輸入 channel 佈局（對應 DataPreprocess4-2.py v8）──
#define TOTAL_CHANNELS 87   // W=15 → 15*3 + 14*3 = 87
#define CH_X_ORIG       0   // X 原始 [  0: 15)
#define CH_Y_ORIG      15   // Y 原始 [ 15: 30)
#define CH_Z_ORIG      30   // Z 原始 [ 30: 45)
#define CH_X_DEL       45   // X 差分 [ 45: 59)
#define CH_Y_DEL       59   // Y 差分 [ 59: 73)
#define CH_Z_DEL       73   // Z 差分 [ 73: 87)

// ═══════════════════════════════════════════════════════
// Burst 讀取
// ═══════════════════════════════════════════════════════
static inline int16_t toFixed(uint8_t msb, uint8_t lsb) {
    int16_t v = (int16_t(msb) << 8) | lsb;
    if (v & 0x4000) v |= 0x8000;
    return v;
}

static bool readSensorBurst(uint8_t dev, int16_t &x, int16_t &y, int16_t &z) {
    Wire.beginTransmission(dev);
    Wire.write(REG_BURST_START);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(dev, (uint8_t)BURST_BYTES) != BURST_BYTES) return false;
    uint8_t buf[BURST_BYTES];
    for (int b = 0; b < BURST_BYTES; b++) buf[b] = Wire.read();
    x = toFixed(buf[0], buf[1]);
    y = toFixed(buf[2], buf[3]);
    z = toFixed(buf[4], buf[5]);
    return true;
}

// ═══════════════════════════════════════════════════════
// 突波濾波器
// ═══════════════════════════════════════════════════════
static float maxDiff3(const float *a, const float *b) {
    float m = 0;
    for (int i = 0; i < 3; i++) m = max(m, fabsf(a[i] - b[i]));
    return m;
}

static void applySpike(int idx, float x, float y, float z) {
    SpikeFilter &f   = gSpike[idx];
    float        cur[3] = {x, y, z};

    if (!f.hasPending) {
        memcpy(f.pending,   cur, 12);
        f.hasPending = true;
        memcpy(f.committed, cur, 12);
        return;
    }

    if (!f.prevValid) {
        memcpy(f.committed, f.pending, 12);
        memcpy(f.prev,      f.pending, 12);
        f.prevValid = true;
        memcpy(f.pending,   cur, 12);
        return;
    }

    bool spike = (maxDiff3(f.prev, f.pending) > SPIKE_DELTA) &&
                 (maxDiff3(f.pending, cur)     > SPIKE_DELTA) &&
                 (maxDiff3(f.prev, cur)         < RETURN_DELTA);

    if (spike) {
        memcpy(f.committed, cur, 12);
        memcpy(f.prev,      cur, 12);
        f.hasPending = false;
    } else {
        memcpy(f.committed, f.pending, 12);
        memcpy(f.prev,      f.pending, 12);
        memcpy(f.pending,   cur,       12);
    }
}

// ═══════════════════════════════════════════════════════
// 標定
// ═══════════════════════════════════════════════════════
static void runCalibration() {
    Serial.println("CALIB_START");
    double   sum[N_SENSOR][3] = {};
    int      cnt[N_SENSOR]    = {};
    uint32_t tEnd = millis() + 2000;

    while (millis() < tEnd) {
        for (int i = 0; i < N_SENSOR; i++) {
            int16_t x, y, z;
            if (!readSensorBurst(SENSOR_ADDR[i], x, y, z)) continue;
            if (INVERTED[i]) { x = -x; y = -y; z = -z; }
            sum[i][0] += x; sum[i][1] += y; sum[i][2] += z;
            cnt[i]++;
        }
        delay(8);
    }

    for (int i = 0; i < N_SENSOR; i++)
        if (cnt[i] > 0)
            for (int a = 0; a < 3; a++)
                gCalib[i][a] = (float)(sum[i][a] / cnt[i]);

    Serial.println("CALIB_DONE");
}

// ═══════════════════════════════════════════════════════
// TFLite Micro 初始化
// ═══════════════════════════════════════════════════════
static void initTFLM() {
    static auto resolver = TFLMgetResolver();
    const tflite::Model *model = tflite::GetModel(TFLM_model_f32_model);
    static tflite::MicroInterpreter interp(model, resolver, gArena, sizeof(gArena));
    gInterp = &interp;

    if (gInterp->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR: AllocateTensors");
        while (1) delay(1000);
    }

    gIn  = gInterp->input(0);
    gOut = gInterp->output(0);
    Serial.printf("TFLM_OK arena=%d bytes\n", (int)gInterp->arena_used_bytes());
}

// ═══════════════════════════════════════════════════════
// 狀態機
// 輸入：sX / sY / sZ 各 16 個值
// 以 3D 向量模 √(X²+Y²+Z²) 判斷活躍感測器數量，決定當前狀態
// ═══════════════════════════════════════════════════════
static PressState updateState(float sX[N_SENSOR],
                               float sY[N_SENSOR],
                               float sZ[N_SENSOR]) {
    int active = 0;
    for (int i = 0; i < N_SENSOR; i++)
        if (sqrtf(sX[i]*sX[i] + sY[i]*sY[i] + sZ[i]*sZ[i]) > SENSOR_ACTIVE_MAG)
            active++;

    if (active >= LARGE_PRESS_MIN) {
        if (++gConsecLarge >= ONSET_CONFIRM) return ST_LARGE;
        return ST_SINGLE;
    }

    gConsecLarge = 0;
    return active > 0 ? ST_SINGLE : ST_IDLE;
}

// ═══════════════════════════════════════════════════════
// 推理核心
// 將 gRingBuf 快照轉換為 87-channel 張量後執行 TFLite Invoke()
// X/Y/Z 三軸各自獨立正規化，對應訓練前處理管線
// ═══════════════════════════════════════════════════════
static inline float fc(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ring[t][i][0]=X  ring[t][i][1]=Y  ring[t][i][2]=Z
static float runInferenceOnSnapshot(const float ring[WINDOW_SIZE][N_SENSOR][3]) {

    // ── 1. 解包原始幀（三軸各自獨立）──────────────────
    float xR[4][4][WINDOW_SIZE];
    float yR[4][4][WINDOW_SIZE];
    float zR[4][4][WINDOW_SIZE];

    for (int t = 0; t < WINDOW_SIZE; t++)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) {
                xR[r][c][t] = ring[t][r*4+c][0]; // X（保留方向符號）
                yR[r][c][t] = ring[t][r*4+c][1]; // Y（保留方向符號）
                zR[r][c][t] = ring[t][r*4+c][2]; // Z
            }

    // ── 2. 計算差分幀（三軸各自）──────────────────────
    float xD[4][4][WINDOW_SIZE-1];
    float yD[4][4][WINDOW_SIZE-1];
    float zD[4][4][WINDOW_SIZE-1];

    for (int t = 0; t < WINDOW_SIZE-1; t++)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) {
                xD[r][c][t] = xR[r][c][t+1] - xR[r][c][t];
                yD[r][c][t] = yR[r][c][t+1] - yR[r][c][t];
                zD[r][c][t] = zR[r][c][t+1] - zR[r][c][t];
            }

    // ── 3. Per-sample、per-axis minmax（原始幀）────────
    // X/Y/Z 各自獨立求 min/max，確保每軸都充分利用 [0,1] 範圍
    // 對應 Python normalize() 中的 minmax() 段
    float xMn= 1e9f, xMx=-1e9f;
    float yMn= 1e9f, yMx=-1e9f;
    float zMn= 1e9f, zMx=-1e9f;

    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            for (int t = 0; t < WINDOW_SIZE; t++) {
                xMn = min(xMn, xR[r][c][t]); xMx = max(xMx, xR[r][c][t]);
                yMn = min(yMn, yR[r][c][t]); yMx = max(yMx, yR[r][c][t]);
                zMn = min(zMn, zR[r][c][t]); zMx = max(zMx, zR[r][c][t]);
            }

    float xRng = (xMx - xMn > 1e-8f) ? (xMx - xMn) : 1e-8f;
    float yRng = (yMx - yMn > 1e-8f) ? (yMx - yMn) : 1e-8f;
    float zRng = (zMx - zMn > 1e-8f) ? (zMx - zMn) : 1e-8f;

    // 差分幀：全局 scale（從 delta_scale.npy 讀入，儲存在 config.h DELTA_SCALE）
    // 對應 Python normalize() 中的 global_center()：0.5 = 無運動
    float ts = 2.0f * DELTA_SCALE;

    // ── 4. 組裝 87-channel 輸入張量（channels-last）────
    // 對應 Python assemble_input()
    float *tIn = gIn->data.f;

    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            // b = 在 flattened (4,4,87) 張量中此像素的起始 index
            int b = r * (4 * TOTAL_CHANNELS) + c * TOTAL_CHANNELS;

            // 原始幀：X / Y / Z 各自 minmax → [0, 1]
            for (int t = 0; t < WINDOW_SIZE; t++) {
                tIn[b + CH_X_ORIG + t] = (xR[r][c][t] - xMn) / xRng;
                tIn[b + CH_Y_ORIG + t] = (yR[r][c][t] - yMn) / yRng;
                tIn[b + CH_Z_ORIG + t] = (zR[r][c][t] - zMn) / zRng;
            }

            // 差分幀：X / Y / Z 各自全局 scale → [0,1]，0.5=無運動
            for (int t = 0; t < WINDOW_SIZE-1; t++) {
                tIn[b + CH_X_DEL + t] = fc(xD[r][c][t] / ts, -0.5f, 0.5f) + 0.5f;
                tIn[b + CH_Y_DEL + t] = fc(yD[r][c][t] / ts, -0.5f, 0.5f) + 0.5f;
                tIn[b + CH_Z_DEL + t] = fc(zD[r][c][t] / ts, -0.5f, 0.5f) + 0.5f;
            }
        }

    if (gInterp->Invoke() != kTfLiteOk) return -1.0f;
    return gOut->data.f[0];
}

// ═══════════════════════════════════════════════════════
// 投票
// ═══════════════════════════════════════════════════════
static void resetVotes() {
    memset(gVoteQ, 0, sizeof(gVoteQ));
    gVoteHead = gVoteFill = 0;
}

static int pushVote(uint8_t v, int *s) {
    gVoteQ[gVoteHead] = v;
    gVoteHead = (gVoteHead + 1) % VOTE_WINDOW;
    if (gVoteFill < VOTE_WINDOW) gVoteFill++;
    if (gVoteFill < VOTE_WINDOW) { *s = gVoteFill; return -1; }
    int sum = 0;
    for (int i = 0; i < VOTE_WINDOW; i++) sum += gVoteQ[i];
    *s = sum;
    return sum >= VOTE_THRESHOLD ? 1 : 0;
}

// ═══════════════════════════════════════════════════════
// 推理結果輪詢
// ═══════════════════════════════════════════════════════
static void pollInferResults() {
    InferResult res;
    while (xQueueReceive(gInferRspQ, &res, 0) == pdPASS) {
        gLatestInfer      = res;
        gLatestInferValid = true;
    }
}

// ═══════════════════════════════════════════════════════
// Session 佇列清空
// 離開 ST_LARGE 時呼叫，排空 req / rsp queue 並作廢快取結果。
// 若 Core 0 正在執行 Invoke()，漏網結果將被 INFER_MAX_AGE_FRAMES 攔截。
// ═══════════════════════════════════════════════════════
static void flushInferQueues() {
    InferJob    dumpJob;
    InferResult dumpRes;
    // 排空待處理 job（Core 0 尚未取走的）
    while (xQueueReceive(gInferReqQ, &dumpJob, 0) == pdPASS) {}
    // 排空已完成結果（Core 0 已算完但 Core 1 未取回的）
    while (xQueueReceive(gInferRspQ, &dumpRes, 0) == pdPASS) {}
    // 作廢 cache 中的最新結果
    gLatestInferValid = false;
}

// ═══════════════════════════════════════════════════════
// 提交推理任務
// 將 gRingBuf 當前窗口複製為 InferJob 並送入 gInferReqQ
// ═══════════════════════════════════════════════════════
static void submitInferJob(uint32_t frame) {
    InferJob job;
    job.src_frame = frame;
    for (int t = 0; t < WINDOW_SIZE; t++) {
        int p = (gBufHead + t) % WINDOW_SIZE;
        for (int i = 0; i < N_SENSOR; i++) {
            job.ring[t][i][0] = gRingBuf[p][i][0]; // X
            job.ring[t][i][1] = gRingBuf[p][i][1]; // Y
            job.ring[t][i][2] = gRingBuf[p][i][2]; // Z
        }
    }

    if (xQueueSend(gInferReqQ, &job, 0) != pdPASS) {
        InferJob dump;
        xQueueReceive(gInferReqQ, &dump, 0);
        xQueueSend(gInferReqQ, &job, 0);
    }
}

// ═══════════════════════════════════════════════════════
// Core 0：Infer Task
// ═══════════════════════════════════════════════════════
static void inferTask(void *param) {
    InferJob    job;
    InferResult out;
    for (;;) {
        if (xQueueReceive(gInferReqQ, &job, portMAX_DELAY) == pdPASS) {
            out.src_frame  = job.src_frame;
            out.infer_prob = runInferenceOnSnapshot(job.ring);
            if (xQueueSend(gInferRspQ, &out, 0) != pdPASS) {
                InferResult dump;
                xQueueReceive(gInferRspQ, &dump, 0);
                xQueueSend(gInferRspQ, &out, 0);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════
// setup()
// ═══════════════════════════════════════════════════════
void setup() {
    Serial.begin(500000);
    Serial.setTxBufferSize(8192);
    delay(2000);

    Serial.print("LAT_HEADER,frame,state");
    for (int i = 0; i < N_SENSOR; i++)
        Serial.printf(",s%dx,s%dy,s%dz", i, i, i);
    for (int i = 0; i < VOTE_WINDOW; i++)
        Serial.printf(",w%d", i);
    Serial.println(",infer_prob,vote");

    Serial.println("BFILL_HEADER,frame,session_id,window_size");

    Wire.begin(I2C_SDA, I2C_SCL);
    Wire.setClock(I2C_FREQ_HZ);
    delay(50);

    runCalibration();
    initTFLM();

    gInferReqQ = xQueueCreate(INFER_REQ_Q_LEN, sizeof(InferJob));
    gInferRspQ = xQueueCreate(INFER_RSP_Q_LEN, sizeof(InferResult));
    if (!gInferReqQ || !gInferRspQ) {
        Serial.println("ERROR: xQueueCreate failed");
        while (1) delay(1000);
    }

    BaseType_t ok = xTaskCreatePinnedToCore(
        inferTask, "InferTask", 12288, nullptr, 3, &gInferTaskHandle, 0
    );
    if (ok != pdPASS) {
        Serial.println("ERROR: xTaskCreatePinnedToCore failed");
        while (1) delay(1000);
    }

    Serial.println("READY");
}

// ═══════════════════════════════════════════════════════
// loop() — Core 1：SENSE → STATE → BUF → VOTE → OUTPUT
// ═══════════════════════════════════════════════════════
void loop() {
    uint32_t t_frame = micros();
    uint32_t frame   = ++gFrame;

    pollInferResults();

    // ── SENSE ──────────────────────────────────────────
    // I2C Burst 讀取 → 極性補償 → 去偏移 → 突波濾波
    float sX[N_SENSOR] = {};
    float sY[N_SENSOR] = {};
    float sZ[N_SENSOR] = {};

    for (int i = 0; i < N_SENSOR; i++) {
        int16_t x, y, z;
        if (!readSensorBurst(SENSOR_ADDR[i], x, y, z)) continue;
        if (INVERTED[i]) { x = -x; y = -y; z = -z; }
        applySpike(i,
            (float)x - gCalib[i][0],
            (float)y - gCalib[i][1],
            (float)z - gCalib[i][2]);
        sX[i] = gSpike[i].committed[0]; // 保留方向符號（突波濾波後輸出）
        sY[i] = gSpike[i].committed[1];
        sZ[i] = gSpike[i].committed[2];
    }

    // ── STATE ──────────────────────────────────────────
    PressState prev = gState;
    gState = updateState(sX, sY, sZ);

    if (prev != ST_LARGE && gState == ST_LARGE) {
        gFillLogged = false;
        gSessionId++;
    }

    if (prev == ST_LARGE && gState != ST_LARGE) {
        resetVotes();
        gBufHead    = 0;
        gBufCount   = 0;
        gFillLogged = false;
        // 清空兩條推理 queue 並作廢快取結果，確保跨 session 零污染
        flushInferQueues();
    }

    // ── BUF ────────────────────────────────────────────
    if (gState == ST_LARGE) {
        for (int i = 0; i < N_SENSOR; i++) {
            gRingBuf[gBufHead][i][0] = sX[i]; // X
            gRingBuf[gBufHead][i][1] = sY[i]; // Y
            gRingBuf[gBufHead][i][2] = sZ[i]; // Z
        }

        gBufHead = (gBufHead + 1) % WINDOW_SIZE;
        if (gBufCount < WINDOW_SIZE) gBufCount++;

        if (gBufCount == WINDOW_SIZE && !gFillLogged) {
            Serial.printf("BFILL,%u,%u,%d\n", frame, gSessionId, WINDOW_SIZE);
            gFillLogged = true;
        }

        if (gBufCount == WINDOW_SIZE) {
            submitInferJob(frame);
        }
    } else {
        pollInferResults();
    }

    // ── VOTE ───────────────────────────────────────────
    // 三重門檻：ST_LARGE 狀態 + 結果未消費 + 結果年齡 ≤ 2 幀
    // 通過後立刻消費（one-result-one-vote），送入滑動窗口多數決
    float inferProb = -1.0f;
    int   voteSum   = 0;
    int   voteRes   = -1;

    if (gState == ST_LARGE &&
        gLatestInferValid &&
        (frame - gLatestInfer.src_frame) <= INFER_MAX_AGE_FRAMES) {

        inferProb         = gLatestInfer.infer_prob;
        gLatestInferValid = false;
        voteRes = pushVote(inferProb >= 0.5f ? 1 : 0, &voteSum);
    }

    // ── OUTPUT ─────────────────────────────────────────
    const char *stStr = gState == ST_IDLE   ? "IDLE"   :
                        gState == ST_SINGLE ? "SINGLE" : "LARGE";

    Serial.printf("LAT,%u,%s", frame, stStr);
    for (int i = 0; i < N_SENSOR; i++)
        Serial.printf(",%.1f,%.1f,%.1f",
            gSpike[i].committed[0],  // X
            gSpike[i].committed[1],  // Y
            gSpike[i].committed[2]); // Z

    // 五窗口各自決策：w0=最舊 → w{VOTE_WINDOW-1}=最新，未填充輸出 -1
    for (int i = 0; i < VOTE_WINDOW; i++) {
        if (gVoteFill == VOTE_WINDOW) {
            Serial.printf(",%d", (int)gVoteQ[(gVoteHead + i) % VOTE_WINDOW]);
        } else if (i < gVoteFill) {
            Serial.printf(",%d", (int)gVoteQ[i]);
        } else {
            Serial.print(",-1");
        }
    }

    Serial.printf(",%.4f,%d\n", inferProb, voteRes);

    // ── 維持 100Hz ─────────────────────────────────────
    uint32_t elapsed = micros() - t_frame;
    if (elapsed < 10000UL) delayMicroseconds(10000UL - elapsed);
}
