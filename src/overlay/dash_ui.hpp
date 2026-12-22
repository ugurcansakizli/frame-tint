// Frame Tint v2 in-headset SteamVR dashboard panel (rendered via software Canvas).
// Adapted from Passthrough PiP for Steam Frame (MIT, (c) 2026 Sippbox).
#pragma once
#include <cstdio>
#include <cstring>
#include <string>
#include "canvas.hpp"

namespace dashui {

constexpr int W = 960, H = 680;

struct Rect {
  float x0, y0, x1, y1;
  bool Hit(float x, float y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
  float cx() const { return (x0 + x1) * 0.5f; }
  float cy() const { return (y0 + y1) * 0.5f; }
};

struct State {
  bool on = true;
  float vivid = 1.8f;
  float balance = 0.6f;
  float steady = 0.20f;
  bool remote = true;
  bool fovea = true;
  bool solid = true;
  bool remoteReady = false;  // a PC address is configured
  bool foveaReady = false;   // started with eye tracking
  std::string webUrl;
  std::string modelName;
  std::string statusMsg;
};

// Top action bar
constexpr Rect kToggleOn  = {500, 32, 740, 102};
constexpr Rect kQuit      = {760, 32, 920, 102};

// Tuning rows: [label]  [-]  [value]  [+]
constexpr Rect kVividDec  = {440, 148, 540, 212};
constexpr Rect kVividInc  = {720, 148, 820, 212};

constexpr Rect kBalDec    = {440, 228, 540, 292};
constexpr Rect kBalInc    = {720, 228, 820, 292};

constexpr Rect kSteadyDec = {440, 308, 540, 372};
constexpr Rect kSteadyInc = {720, 308, 820, 372};

// Toggles row
constexpr Rect kRemoteBtn = {40,  404, 320, 472};
constexpr Rect kFoveaBtn  = {340, 404, 620, 472};
constexpr Rect kSolidBtn  = {640, 404, 920, 472};

// Model switcher row
constexpr Rect kModelPrev = {40,  496, 200, 560};
constexpr Rect kModelNext = {760, 496, 920, 560};

// Presets + Save row
constexpr Rect kPreNat    = {40,  584, 240, 646};
constexpr Rect kPreVivid  = {260, 584, 460, 646};
constexpr Rect kPreZero   = {480, 584, 680, 646};
constexpr Rect kSaveBtn   = {700, 584, 920, 646};

inline void DrawBtn(framepip::Canvas &c, const Rect &r, const std::string &label, framepip::Color bg,
                    float fontSize = 30.f, framepip::Color fg = {255, 255, 255}) {
  c.FillRoundRect(r.x0, r.y0, r.x1, r.y1, 16, bg);
  c.Text(r.cx(), r.cy() + fontSize * 0.34f, fontSize, label, fg, true, framepip::Align::Center);
}

inline void DrawRow(framepip::Canvas &c, float y0, const std::string &title, float val, const Rect &dec, const Rect &inc) {
  using framepip::Color;
  using framepip::Align;
  c.Text(44, y0 + 44, 32, title, {220, 226, 236});
  DrawBtn(c, dec, "-", {54, 62, 78}, 42);
  char buf[32];
  snprintf(buf, sizeof buf, "%.2f", val);
  c.Text((dec.x1 + inc.x0) * 0.5f, y0 + 44, 34, buf, {110, 175, 255}, true, Align::Center);
  DrawBtn(c, inc, "+", {54, 62, 78}, 42);
}

inline void Draw(framepip::Canvas &c, const State &st) {
  using framepip::Color;
  using framepip::Align;
  c.Clear({18, 21, 28});

  // Header
  c.Text(44, 78, 46, "Frame Tint v2", {242, 245, 250}, true);
  c.FillCircle(375, 65, 11, st.on ? Color{68, 210, 122} : Color{130, 134, 146});
  c.Text(396, 75, 28, st.on ? "ON" : "OFF", st.on ? Color{140, 235, 175} : Color{165, 170, 182}, true);
  DrawBtn(c, kToggleOn, st.on ? "Switch OFF" : "Switch ON", st.on ? Color{64, 72, 92} : Color{48, 152, 94}, 30);
  DrawBtn(c, kQuit, "Quit", {135, 54, 54}, 30);

  // Divider
  c.Line(40, 124, W - 40, 124, 2, {38, 44, 58});

  // Tuning rows
  DrawRow(c, 148, "Vivid (saturation)", st.vivid, kVividDec, kVividInc);
  DrawRow(c, 228, "White Balance", st.balance, kBalDec, kBalInc);
  DrawRow(c, 308, "Steady (response)", st.steady, kSteadyDec, kSteadyInc);

  // Toggles
  Color onBg{40, 122, 82}, offBg{48, 54, 68};
  DrawBtn(c, kRemoteBtn, !st.remoteReady ? "PC GPU: not set up" : st.remote ? "PC GPU: ON" : "PC GPU: OFF", st.remote ? onBg : offBg, 28);
  DrawBtn(c, kFoveaBtn, !st.foveaReady ? "Eye Fovea: not set up" : st.fovea ? "Eye Fovea: ON" : "Eye Fovea: OFF", st.fovea ? onBg : offBg, 28);
  DrawBtn(c, kSolidBtn, st.solid ? "Solid: ON" : "Solid: OFF", st.solid ? onBg : offBg, 28);

  // Model switcher
  DrawBtn(c, kModelPrev, "< Model", {54, 62, 78}, 26);
  std::string modelLabel = st.modelName.empty() ? "default model" : st.modelName;
  if (st.remote) modelLabel = "PC GPU (fallback: " + modelLabel + ")";
  if (modelLabel.size() > 40) modelLabel = modelLabel.substr(0, 39) + "...";
  c.Text(W * 0.5f, 526, 24, modelLabel, {225, 232, 244}, true, Align::Center);
  if (!st.statusMsg.empty())
    c.Text(W * 0.5f, 554, 20, st.statusMsg, {120, 215, 160}, false, Align::Center);
  else if (!st.webUrl.empty())
    c.Text(W * 0.5f, 554, 20, st.webUrl, {150, 170, 200}, false, Align::Center);
  DrawBtn(c, kModelNext, "Model >", {54, 62, 78}, 26);

  // Presets & Save
  DrawBtn(c, kPreNat, "Natural", {46, 56, 76}, 26);
  DrawBtn(c, kPreVivid, "Vivid", {46, 56, 76}, 26);
  DrawBtn(c, kPreZero, "Zero Sepia", {46, 56, 76}, 26);
  DrawBtn(c, kSaveBtn, "Save Config", {58, 118, 220}, 28);
}

inline void DrawThumb(framepip::Canvas &c) {
  c.Clear({22, 24, 30});
  c.FillCircle(48, 50, 30, {235, 80, 80});
  c.FillCircle(80, 50, 30, {80, 200, 110});
  c.FillCircle(64, 80, 30, {80, 130, 240});
}

}  // namespace dashui
