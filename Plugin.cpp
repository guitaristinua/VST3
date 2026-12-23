#include <juce_audio_utils/juce_audio_utils.h>
#include <cmath>
#include <vector>
using namespace juce;

enum { IN, HPF, GATE, C1T, C1R, C2T, C2R, DSF, DST, MUD, PRES, AIR, SAT, DLT, DLM, RVS, RVM, OUT, CEIL, NUM };
struct Spec { const char* name; float lo, hi, def; };
static const Spec specs[NUM] = {
 {"Input dB",-24,24,0}, {"Low cut Hz",20,300,90}, {"Gate dB",-80,-20,-60},
 {"Comp1 threshold",-50,0,-18}, {"Comp1 ratio",1,12,4}, {"Comp2 threshold",-50,0,-22}, {"Comp2 ratio",1,6,2},
 {"DeEss Hz",3000,10000,6000}, {"DeEss threshold",-60,0,-28}, {"Mud 300 dB",-12,6,-3},
 {"Presence 4k dB",-6,9,2.5f}, {"Air 11k dB",-6,12,3}, {"Saturation %",0,100,20},
 {"Delay ms",50,900,300}, {"Delay %",0,50,8}, {"Reverb size %",0,100,60}, {"Reverb %",0,60,12},
 {"Output dB",-24,18,3}, {"Ceiling dB",-12,0,-1} };

struct Comp {
  float env = 0;
  float run(float lvl, float th, float ratio, float a, float r) {
    float over = Decibels::gainToDecibels(lvl, -140.0f) - th;
    float t = over > 0 ? over * (1 - 1 / ratio) : 0;
    env = t + (env - t) * (t > env ? a : r);
    return Decibels::decibelsToGain(-env);
  }
};

class VocalChain : public AudioProcessor {
public:
  AudioProcessorValueTreeState state;
  VocalChain() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
      .withOutput("Out", AudioChannelSet::stereo())), state(*this, nullptr, "P", layout()) {
    for (int i = 0; i < NUM; ++i) p[i] = state.getRawParameterValue(String(i));
  }
  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < NUM; ++i)
      l.add(std::make_unique<AudioParameterFloat>(ParameterID{String(i), 1}, specs[i].name,
            specs[i].lo, specs[i].hi, specs[i].def));
    return l;
  }
  void prepareToPlay(double rate, int) override {
    sr = rate;
    for (auto& c : f) for (auto& x : c) x.reset();
    dl[0].assign((size_t) sr, 0); dl[1].assign((size_t) sr, 0); pos = 0;
    verb.setSampleRate(sr); verb.reset();
    k1 = {}; k2 = {}; ds = {};
    det = rms = lp[0] = lp[1] = 0; gate = lim = 1;
  }
  void releaseResources() override {}
  bool isBusesLayoutSupported(const BusesLayout& b) const override {
    auto o = b.getMainOutputChannelSet();
    return o == b.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
  }
  void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override {
    ScopedNoDenormals nd;
    float v[NUM]; for (int i = 0; i < NUM; ++i) v[i] = p[i]->load();
    auto g = [](float d) { return Decibels::decibelsToGain(d, -140.0f); };
    auto co = [this](float ms) { return (float) std::exp(-1.0 / (ms * 0.001 * sr)); };
    double air = jmin(11000.0, sr * 0.45);
    for (auto& c : f) {
      c[0].setCoefficients(IIRCoefficients::makeHighPass(sr, v[HPF]));
      c[1].setCoefficients(IIRCoefficients::makePeakFilter(sr, 300, 1.0, g(v[MUD])));
      c[2].setCoefficients(IIRCoefficients::makePeakFilter(sr, 4000, 0.8, g(v[PRES])));
      c[3].setCoefficients(IIRCoefficients::makeHighShelf(sr, air, 0.707, g(v[AIR])));
      c[4].setCoefficients(IIRCoefficients::makeHighPass(sr, v[DSF]));
    }
    Reverb::Parameters rp;
    rp.roomSize = v[RVS] / 100; rp.wetLevel = v[RVM] / 100 * 0.6f; rp.dryLevel = 0; rp.damping = 0.6f;
    verb.setParameters(rp);
    float inG = g(v[IN]), outG = g(v[OUT]), ceil = g(v[CEIL]), gateLin = g(v[GATE]);
    float dk = 1 - (float) std::exp(-MathConstants<double>::twoPi * v[DSF] / sr);
    float drive = 1 + v[SAT] * 0.03f, dr = co(80), go = co(2), gc = co(150);
    float a1 = co(3), r1 = co(60), a2 = co(25), r2 = co(250), da = co(1), dd = co(50), lr = co(100);
    int size = (int) dl[0].size(), len = jlimit(1, size - 1, (int) (v[DLT] * 0.001 * sr));
    auto* L = buf.getWritePointer(0);
    auto* R = buf.getNumChannels() > 1 ? buf.getWritePointer(1) : nullptr;
    for (int n = 0; n < buf.getNumSamples(); ++n) {
      float x[2] = { L[n], R ? R[n] : L[n] };
      for (int c = 0; c < 2; ++c) x[c] = f[c][0].processSingleSampleRaw(x[c] * inG);
      auto peak = [&x] { return jmax(std::abs(x[0]), std::abs(x[1])); };
      auto mul = [&x](float m) { x[0] *= m; x[1] *= m; };
      det = jmax(peak(), det * dr);
      float t = det > gateLin ? 1.0f : 0.1f;
      gate = t + (gate - t) * (t > gate ? go : gc); mul(gate);
      mul(k1.run(peak(), v[C1T], v[C1R], a1, r1));
      float pk = peak(); rms = rms * r1 + (1 - r1) * pk * pk;
      mul(k2.run(std::sqrt(rms), v[C2T], v[C2R], a2, r2));
      float sib = 0;
      for (int c = 0; c < 2; ++c) sib = jmax(sib, std::abs(f[c][4].processSingleSampleRaw(x[c])));
      float dg = ds.run(sib, v[DST], 4, da, dd);
      for (int c = 0; c < 2; ++c) {
        lp[c] += dk * (x[c] - lp[c]);
        x[c] = lp[c] + (x[c] - lp[c]) * dg;
        for (int i = 1; i < 4; ++i) x[c] = f[c][i].processSingleSampleRaw(x[c]);
        if (v[SAT] > 0) x[c] = std::tanh(x[c] * drive) / drive;
      }
      int rd = (pos - len + size) % size;
      float eL = dl[0][(size_t) rd], eR = dl[1][(size_t) rd];
      dl[0][(size_t) pos] = (x[0] + x[1]) * 0.5f + eR * 0.3f;
      dl[1][(size_t) pos] = eL * 0.6f;
      pos = (pos + 1) % size;
      float wl = x[0], wr = x[1];
      verb.processStereo(&wl, &wr, 1);
      x[0] = (x[0] + eL * v[DLM] / 100 + wl) * outG;
      x[1] = (x[1] + eR * v[DLM] / 100 + wr) * outG;
      float need = peak() > ceil ? ceil / peak() : 1.0f;
      lim = need < lim ? need : need + (lim - need) * lr; mul(lim);
      if (R) { L[n] = x[0]; R[n] = x[1]; } else L[n] = 0.5f * (x[0] + x[1]);
    }
  }
  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const String getName() const override { return "Vocal Chain"; }
  bool acceptsMidi() const override { return false; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 4; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const String getProgramName(int) override { return {}; }
  void changeProgramName(int, const String&) override {}
  void getStateInformation(MemoryBlock& m) override { if (auto x = state.copyState().createXml()) copyXmlToBinary(*x, m); }
  void setStateInformation(const void* d, int n) override {
    if (auto x = getXmlFromBinary(d, n)) state.replaceState(ValueTree::fromXml(*x));
  }
private:
  std::atomic<float>* p[NUM];
  IIRFilter f[2][5];
  Reverb verb;
  Comp k1, k2, ds;
  std::vector<float> dl[2];
  double sr = 44100;
  int pos = 0;
  float det = 0, rms = 0, lp[2] = {}, gate = 1, lim = 1;
};

class Editor : public AudioProcessorEditor {
public:
  Editor(VocalChain& v) : AudioProcessorEditor(v), proc(v), knobs(v) {
    box.addItemList({"Pop", "Rap", "Ballad"}, 1);
    box.setTextWhenNothingSelected("Preset...");
    box.onChange = [this] { apply(box.getSelectedId() - 1); };
    addAndMakeVisible(box); addAndMakeVisible(knobs);
    setSize(500, 600);
  }
  void resized() override { auto r = getLocalBounds(); box.setBounds(r.removeFromTop(36).reduced(6)); knobs.setBounds(r); }
private:
  void apply(int i) {
    if (i < 0) return;
    const int ids[] = {HPF, C1T, C1R, C2T, C2R, DST, MUD, PRES, AIR, SAT, DLT, DLM, RVS, RVM};
    const float t[3][14] = {
      {90,-18,4,-22,2,-28,-3,2.5f,3,20,300,8,60,12},
      {100,-20,6,-24,3,-30,-4,3.5f,2,35,220,6,30,5},
      {75,-16,3,-20,1.8f,-28,-2,1,3,10,420,10,80,22} };
    for (int k = 0; k < 14; ++k) {
      auto* par = proc.state.getParameter(String(ids[k]));
      par->setValueNotifyingHost(par->convertTo0to1(t[i][k]));
    }
  }
  VocalChain& proc;
  ComboBox box;
  GenericAudioProcessorEditor knobs;
};
AudioProcessorEditor* VocalChain::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new VocalChain(); }
