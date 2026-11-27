/*
 * plant_sham_logger.ino — two-channel AD8232 logger (living plant + sham) with
 * Sensirion SCD41 (CO2/T/RH) and SGP40 (VOC index) on one ESP32-S3.
 *
 * Purpose: sham-controlled replication for sensors-4677705 (revision).
 * Both AD8232 modules share supply, ground and clock, so any supply / I2C
 * crosstalk from the gas sensors appears identically on both channels and
 * cancels in plant − sham.
 *
 * Wiring (ESP32-S3; ADC1 pins only, ADC2 is unusable while WiFi is on):
 *   AD8232 #1 (PLANT) OUTPUT -> GPIO4      LO+ -> GPIO6   LO- -> GPIO7
 *   AD8232 #2 (SHAM)  OUTPUT -> GPIO5      LO+ -> GPIO15  LO- -> GPIO16
 *   both AD8232: 3V3, GND; SDN unconnected (or tied high)
 *   electrode: single Ag/AgCl pad on the "+" input (RA) of each module,
 *              identical lead length; "-" and RL unconnected, as in Study 1
 *   SCD41 + SGP40 on I2C: SDA -> GPIO8, SCL -> GPIO9
 *
 * Sampling: both AD8232 outputs are read in the same loop pass at ~100 Hz
 * (consecutive analogRead calls, < 100 µs apart). Every second the sketch
 * emits one CSV line with mean / RMS / min / max per channel plus gas data.
 * Keep everything the sketch emits (the analysis reduces later).
 *
 * The role of the two modules (which one is on the plant) is swapped halfway
 * through the recording campaign. Record the swap with the SWAP flag below so
 * the column names stay "plant"/"sham" and the hardware identity is logged.
 *
 * Libraries (Arduino Library Manager): "Sensirion I2C SCD4x",
 * "Sensirion I2C SGP40", "Sensirion Gas Index Algorithm".
 */

#include <Wire.h>
#include <SensirionI2CScd4x.h>
#include <SensirionI2CSgp40.h>
#include <VOCGasIndexAlgorithm.h>

// ---- configuration ---------------------------------------------------------
#define PIN_PLANT_OUT 4
#define PIN_PLANT_LOP 6
#define PIN_PLANT_LOM 7
#define PIN_SHAM_OUT  5
#define PIN_SHAM_LOP  15
#define PIN_SHAM_LOM  16
#define PIN_SDA 8
#define PIN_SCL 9

// 0: module #1 on plant, #2 on sham (first half of campaign)
// 1: module #2 on plant, #1 on sham (second half, after physical swap)
#define SWAP 0

// 0: no shroud; 1: grounded foil shroud over plant AND sham (log per session)
#define SHIELD 0

const uint32_t SAMPLE_INTERVAL_US = 10000;   // 100 Hz raw ADC
const float    ADC_REF_MV = 3300.0f;         // after 12-bit, 0..4095
// ---------------------------------------------------------------------------

SensirionI2CScd4x   scd4x;
SensirionI2CSgp40   sgp40;
VOCGasIndexAlgorithm vocAlgo;

struct Acc {
  double sum = 0, sumsq = 0;
  float  mn = 1e9, mx = -1e9;
  uint32_t n = 0;
  uint32_t leadsOff = 0;
  void add(float v, bool lo) {
    sum += v; sumsq += (double)v * v; n++;
    if (v < mn) mn = v; if (v > mx) mx = v;
    if (lo) leadsOff++;
  }
  void reset() { sum = sumsq = 0; mn = 1e9; mx = -1e9; n = 0; leadsOff = 0; }
};

Acc accPlant, accSham;
float co2 = NAN, tempC = NAN, rh = NAN;
int32_t vocIndex = -1;
uint16_t vocRaw = 0;
uint32_t lastSampleUs = 0, lastSecondMs = 0, secondsSinceGas = 0;

static inline float readMv(int pin) {
  return analogRead(pin) * ADC_REF_MV / 4095.0f;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  pinMode(PIN_PLANT_LOP, INPUT); pinMode(PIN_PLANT_LOM, INPUT);
  pinMode(PIN_SHAM_LOP, INPUT);  pinMode(PIN_SHAM_LOM, INPUT);

  Wire.begin(PIN_SDA, PIN_SCL);
  scd4x.begin(Wire);
  scd4x.stopPeriodicMeasurement();
  scd4x.startPeriodicMeasurement();        // 5 s cadence
  sgp40.begin(Wire);

  Serial.println("timestamp_ms,swap,shield,"
                 "plant_mean_mv,plant_rms_mv,plant_min_mv,plant_max_mv,plant_leadsoff_frac,"
                 "sham_mean_mv,sham_rms_mv,sham_min_mv,sham_max_mv,sham_leadsoff_frac,"
                 "n_samples,co2,temperature,humidity,voc_raw,voc_index");
  lastSecondMs = millis();
}

void loop() {
  // ---- 100 Hz paired ADC sampling -----------------------------------------
  uint32_t nowUs = micros();
  if (nowUs - lastSampleUs >= SAMPLE_INTERVAL_US) {
    lastSampleUs = nowUs;
    int pinPlant = SWAP ? PIN_SHAM_OUT : PIN_PLANT_OUT;
    int pinSham  = SWAP ? PIN_PLANT_OUT : PIN_SHAM_OUT;
    int loPlantP = SWAP ? PIN_SHAM_LOP : PIN_PLANT_LOP;
    int loPlantM = SWAP ? PIN_SHAM_LOM : PIN_PLANT_LOM;
    int loShamP  = SWAP ? PIN_PLANT_LOP : PIN_SHAM_LOP;
    int loShamM  = SWAP ? PIN_PLANT_LOM : PIN_SHAM_LOM;

    float vp = readMv(pinPlant);
    float vs = readMv(pinSham);
    bool loP = digitalRead(loPlantP) || digitalRead(loPlantM);
    bool loS = digitalRead(loShamP)  || digitalRead(loShamM);
    accPlant.add(vp, loP);
    accSham.add(vs, loS);
  }

  // ---- once per second: emit a CSV row --------------------------------------
  uint32_t nowMs = millis();
  if (nowMs - lastSecondMs >= 1000) {
    lastSecondMs += 1000;

    // gas sensors: SCD41 has new data every 5 s; SGP40 is read every second
    uint16_t co2raw; float t, h;
    bool ready = false;
    if (scd4x.getDataReadyFlag(ready) == 0 && ready) {
      if (scd4x.readMeasurement(co2raw, t, h) == 0 && co2raw != 0) {
        co2 = co2raw; tempC = t; rh = h;
      }
    }
    uint16_t rhTicks = isnan(rh) ? 0x8000 : (uint16_t)(rh * 65535.0f / 100.0f);
    uint16_t tTicks  = isnan(tempC) ? 0x6666 : (uint16_t)((tempC + 45.0f) * 65535.0f / 175.0f);
    if (sgp40.measureRawSignal(rhTicks, tTicks, vocRaw) == 0) {
      vocIndex = vocAlgo.process(vocRaw);
    }

    auto emit = [](Acc &a) {
      float n = a.n ? a.n : 1;
      float mean = a.sum / n;
      float rms  = sqrt(a.sumsq / n);
      Serial.printf("%.2f,%.2f,%.2f,%.2f,%.3f,", mean, rms, a.mn, a.mx, a.leadsOff / n);
    };
    Serial.printf("%lu,%d,%d,", (unsigned long)nowMs, SWAP, SHIELD);
    emit(accPlant);
    emit(accSham);
    Serial.printf("%lu,", (unsigned long)accPlant.n);
    if (isnan(co2)) Serial.print(",,"); else Serial.printf("%.0f,%.2f,%.2f", co2, tempC, rh);
    Serial.printf(",%u,%ld\n", vocRaw, (long)vocIndex);

    accPlant.reset(); accSham.reset();
  }
}
