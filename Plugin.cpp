#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <vector>
using namespace juce;

// Phase vocoder: pitch and formants move independently
struct Shifter
{
    static constexpr int N = 2048, H = 512, B = N / 2 + 1;
    dsp::FFT fft { 11 };
    std::array<float, N> in {}, out {}, win {};
    std::array<float, 2 * N> d {};
    std::array<float, B> mag {}, freq {}, env {}, last {}, sum {};
    int pos = 0, count = 0;

    Shifter() { for (int i = 0; i < N; ++i) win[i] = 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * i / N); }
    void reset() { in = {}; out = {}; last = {}; sum = {}; pos = count = 0; }

    float process (float x, float pitch, float formant, bool robot)
    {
        in[pos] = x;
        float y = out[pos];
        out[pos] = 0;
        pos = (pos + 1) % N;
        if (++count == H) { count = 0; frame (pitch, formant, robot); }
        return y;
    }

    void frame (float pitch, float formant, bool robot)
    {
        const float twoPi = MathConstants<float>::twoPi, expected = twoPi * H / N;
        d = {};
        for (int i = 0; i < N; ++i) d[i] = in[(pos + i) % N] * win[i];
        fft.performRealOnlyForwardTransform (d.data());

        for (int k = 0; k < B; ++k)
        {
            float re = d[2 * k], im = d[2 * k + 1], ph = std::atan2 (im, re);
            mag[k] = std::sqrt (re * re + im * im);
            float dev = std::remainder (ph - last[k] - k * expected, twoPi);
            last[k] = ph;
            freq[k] = k + dev / expected;
        }
        for (int k = 0; k < B; ++k)   // smoothed spectrum = formant shape
        {
            float s = 0; int n = 0;
            for (int j = jmax (0, k - 12); j <= jmin (B - 1, k + 12); ++j, ++n) s += mag[j];
            env[k] = s / n + 1.0e-9f;
        }
        for (int k = 0; k < B; ++k)
        {
            int src = roundToInt (k / pitch);
            int f = jmin (B - 1, roundToInt (k / formant));
            float m = 0;
            if (src < B)
            {
                m = mag[src] / env[src] * env[f];
                sum[k] = std::remainder (sum[k] + freq[src] * pitch * expected, twoPi);
            }
            float ph = robot ? MathConstants<float>::pi * k : sum[k];
            d[2 * k] = m * std::cos (ph);
            d[2 * k + 1] = m * std::sin (ph);
        }
        for (int k = 1; k < N / 2; ++k) { d[2 * (N - k)] = d[2 * k]; d[2 * (N - k) + 1] = -d[2 * k + 1]; }
        fft.performRealOnlyInverseTransform (d.data());
        for (int i = 0; i < N; ++i) out[(pos + i) % N] += d[i] * win[i] / 1.5f;
    }
};

struct Ring
{
    std::vector<float> b; int w = 0;
    void prepare (int size) { b.assign ((size_t) size, 0.0f); w = 0; }
    void push (float x) { b[(size_t) w] = x; w = (w + 1) % (int) b.size(); }
    float read (float delay) const   // delay in samples, at least 1
    {
        int n = (int) b.size();
        float p = std::fmod (w - delay + 2 * n, (float) n);
        int i = (int) p; float t = p - i;
        return b[(size_t) i] * (1 - t) + b[(size_t) ((i + 1) % n)] * t;
    }
};

// One-knob, three-band dynamics: each band adapts to its own average level
struct Focus
{
    float amount = 0, c1 = 0, c2 = 0, lp1 = 0, lp2 = 0, att = 0, rel = 0, avgC = 0;
    float env[3] {}, avg[3] {};
    void prepare (double sr)
    {
        auto coef = [sr] (double seconds) { return (float) std::exp (-1.0 / (seconds * sr)); };
        c1 = (float) std::exp (-MathConstants<double>::twoPi * 250.0 / sr);
        c2 = (float) std::exp (-MathConstants<double>::twoPi * 4000.0 / sr);
        att = coef (0.005); rel = coef (0.08); avgC = coef (1.0);
        lp1 = lp2 = 0;
        for (int i = 0; i < 3; ++i) env[i] = avg[i] = 0;
    }
    float process (float x)
    {
        lp1 = x + c1 * (lp1 - x);
        lp2 = x + c2 * (lp2 - x);
        const float band[3] = { lp1, lp2 - lp1, x - lp2 };
        float y = 0;
        for (int i = 0; i < 3; ++i)
        {
            float in = std::abs (band[i]);
            env[i] = in + (in > env[i] ? att : rel) * (env[i] - in);
            if (env[i] > 0.003f) avg[i] = env[i] + avgC * (avg[i] - env[i]);   // ignore silence
            float db = 0;
            if (env[i] > 0.003f && avg[i] > 0.003f)
            {
                float over = Decibels::gainToDecibels (env[i] / avg[i]);
                db = jlimit (-12.0f, 6.0f, -over * (over > 0 ? 0.6f : 0.3f)) + 2.0f;
            }
            y += band[i] * Decibels::decibelsToGain (db * amount);
        }
        return y;
    }
};

// Channel strip: gate, low cut, de-esser, compressor, EQ, saturation
struct Strip
{
    IIRFilter cut, ess, low, mid, high;
    Focus focus;
    float gateEnv = 0, gateGain = 1, essEnv = 0, compEnv = 0, aFast = 0, aSlow = 0;
    float thresh = 0, ratio = 1, gateTh = 0, deess = 0, drive = 0;

    void prepare (double sr)
    {
        cut.reset(); ess.reset(); low.reset(); mid.reset(); high.reset();
        gateEnv = essEnv = compEnv = 0; gateGain = 1;
        focus.prepare (sr);
        aFast = (float) std::exp (-1.0 / (0.005 * sr));
        aSlow = (float) std::exp (-1.0 / (0.120 * sr));
        ess.setCoefficients (IIRCoefficients::makeHighPass (sr, 6000.0));
    }
    float follow (float& env, float x)
    {
        float in = std::abs (x), a = in > env ? aFast : aSlow;
        return env = in + a * (env - in);
    }
    float process (float x)
    {
        float target = follow (gateEnv, x) < gateTh ? 0.0f : 1.0f;
        gateGain += (target - gateGain) * (1 - (target > gateGain ? aFast : aSlow));
        x = cut.processSingleSampleRaw (x * gateGain);

        float s = ess.processSingleSampleRaw (x);
        float level = follow (essEnv, s);
        if (level > 0.03f) x -= s * deess * (1 - 0.03f / level);

        float db = Decibels::gainToDecibels (follow (compEnv, x));
        float over = jmax (0.0f, db - thresh);
        x *= Decibels::decibelsToGain (-over * (1 - 1 / ratio) - thresh * (1 - 1 / ratio) * 0.5f);

        x = focus.process (x);
        x = high.processSingleSampleRaw (mid.processSingleSampleRaw (low.processSingleSampleRaw (x)));
        if (drive > 0) { float g = 1 + 5 * drive; x = std::tanh (x * g) / std::sqrt (g); }
        return x;
    }
};

struct Blender : AudioProcessor
{
    AudioProcessorValueTreeState state;
    Shifter shifter; Strip strip; Ring dry, dbl, echo; Reverb reverb;
    double sr = 44100; float lfo = 0;

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        auto add = [&] (const char* id, const char* name, float lo, float hi, float def)
        { l.add (std::make_unique<AudioParameterFloat> (ParameterID { id, 1 }, name, NormalisableRange<float> (lo, hi, 0.01f), def)); };
        add ("pitch", "Pitch", -12, 12, 0);
        add ("formant", "Formant", -12, 12, 0);
        add ("double", "Doubler", 0, 1, 0.4f);
        add ("echo", "Echo", 0, 1, 0);
        add ("reverb", "Reverb", 0, 1, 0.1f);
        add ("mix", "Mix", 0, 1, 1);
        add ("gate", "Gate", -80, -20, -80);
        add ("lowcut", "Low Cut", 20, 300, 80);
        add ("deess", "De-ess", 0, 1, 0);
        add ("thresh", "Comp Thresh", -40, 0, 0);
        add ("ratio", "Comp Ratio", 1, 10, 3);
        add ("low", "Low EQ", -12, 12, 0);
        add ("mid", "Mid EQ", -12, 12, 0);
        add ("high", "High EQ", -12, 12, 0);
        add ("drive", "Saturation", 0, 1, 0);
        add ("focus", "Focus", 0, 1, 0);
        l.add (std::make_unique<AudioParameterBool> (ParameterID { "robot", 1 }, "Robot", false));
        return l;
    }

    Blender() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())),
                state (*this, nullptr, "state", layout()) {}

    void prepareToPlay (double rate, int) override
    {
        sr = rate; shifter.reset(); strip.prepare (sr); lfo = 0;
        dry.prepare (Shifter::N + 1); dbl.prepare ((int) (sr * 0.1)); echo.prepare ((int) (sr * 0.5));
        reverb.setSampleRate (sr); reverb.reset();
        setLatencySamples (Shifter::N);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& b) const override
    { return b.getMainInputChannelSet() == AudioChannelSet::stereo() && b.getMainOutputChannelSet() == AudioChannelSet::stereo(); }

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        auto get = [this] (const char* id) { return state.getRawParameterValue (id)->load(); };
        const float pitch = std::pow (2.0f, get ("pitch") / 12), formant = std::pow (2.0f, get ("formant") / 12);
        const float dAmt = get ("double"), eAmt = get ("echo"), rAmt = get ("reverb"), mix = get ("mix");
        const bool robot = get ("robot") > 0.5f;
        auto gain = [&] (const char* id) { return Decibels::decibelsToGain (get (id)); };
        strip.cut.setCoefficients (IIRCoefficients::makeHighPass (sr, get ("lowcut")));
        strip.low.setCoefficients (IIRCoefficients::makeLowShelf (sr, 200.0, 0.7, gain ("low")));
        strip.mid.setCoefficients (IIRCoefficients::makePeakFilter (sr, 1500.0, 0.8, gain ("mid")));
        strip.high.setCoefficients (IIRCoefficients::makeHighShelf (sr, 7000.0, 0.7, gain ("high")));
        strip.gateTh = get ("gate") <= -79.5f ? 0.0f : gain ("gate");
        strip.thresh = get ("thresh"); strip.ratio = get ("ratio");
        strip.deess = get ("deess"); strip.drive = get ("drive");
        strip.focus.amount = get ("focus");
        float* L = buf.getWritePointer (0);
        float* R = buf.getWritePointer (1);

        for (int i = 0; i < buf.getNumSamples(); ++i)
        {
            float x = strip.process (0.5f * (L[i] + R[i]));
            dry.push (x);
            float clean = dry.read (Shifter::N + 1);
            float wet = shifter.process (x, pitch, formant, robot);
            float v = clean * (1 - mix) + wet * mix;

            lfo = std::fmod (lfo + (float) (0.6 / sr), 1.0f);
            float m = std::sin (MathConstants<float>::twoPi * lfo);
            dbl.push (v);
            float a = dbl.read ((float) sr * (0.018f + 0.002f * m));
            float b = dbl.read ((float) sr * (0.029f - 0.002f * m));

            float e = echo.read ((float) sr * 0.3f);
            echo.push (v + e * 0.35f);

            L[i] = v + dAmt * 0.7f * a + eAmt * e;
            R[i] = v + dAmt * 0.7f * b + eAmt * e;
        }
        Reverb::Parameters p;
        p.roomSize = 0.55f; p.wetLevel = rAmt * 0.4f; p.dryLevel = 0.5f; p.width = 1.0f;
        reverb.setParameters (p);
        reverb.processStereo (L, R, buf.getNumSamples());
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Younes Blender"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& m) override
    { if (auto xml = state.copyState().createXml()) copyXmlToBinary (*xml, m); }
    void setStateInformation (const void* data, int size) override
    { if (auto xml = getXmlFromBinary (data, size)) state.replaceState (ValueTree::fromXml (*xml)); }
};

struct Editor : AudioProcessorEditor
{
    using SA = AudioProcessorValueTreeState::SliderAttachment;
    Slider knob[16]; Label name[16]; std::unique_ptr<SA> att[16];
    ToggleButton robot { "Robot" };
    AudioProcessorValueTreeState::ButtonAttachment robotAtt;

    Editor (Blender& p) : AudioProcessorEditor (p), robotAtt (p.state, "robot", robot)
    {
        const char* ids[] = { "pitch", "formant", "double", "echo", "reverb", "mix",
                              "gate", "lowcut", "deess", "thresh", "ratio", "low", "mid", "high", "drive", "focus" };
        const char* names[] = { "Pitch", "Formant", "Doubler", "Echo", "Reverb", "Mix",
                                "Gate", "Low Cut", "De-ess", "Comp Thresh", "Comp Ratio", "Low EQ", "Mid EQ", "High EQ", "Saturation", "Focus" };
        for (int i = 0; i < 16; ++i)
        {
            knob[i].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle (Slider::TextBoxBelow, false, 70, 20);
            knob[i].setColour (Slider::rotarySliderFillColourId, Colours::orange);
            name[i].setText (names[i], dontSendNotification);
            name[i].setJustificationType (Justification::centred);
            addAndMakeVisible (knob[i]); addAndMakeVisible (name[i]);
            att[i] = std::make_unique<SA> (p.state, ids[i], knob[i]);
        }
        addAndMakeVisible (robot);
        setSize (600, 440);
    }
    void paint (Graphics& g) override
    {
        g.fillAll (Colour (0xff17171f));
        g.setColour (Colours::orange);
        g.setFont (28.0f);
        g.drawText ("YOUNES BLENDER", 0, 10, getWidth(), 40, Justification::centred);
    }
    void resized() override
    {
        for (int i = 0; i < 16; ++i)
        {
            int x = (i % 6) * 100, y = 60 + (i / 6) * 120;
            name[i].setBounds (x, y, 100, 20); knob[i].setBounds (x, y + 20, 100, 95);
        }
        robot.setBounds (430, 340, 100, 26);
    }
};

AudioProcessorEditor* Blender::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Blender(); }
