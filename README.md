# MMLU-Redux 2.0 🧠🤖

**Are You Smarter than a Com-Puter?**

An interactive quiz game that pits your knowledge against an AI model using the MMLU-Redux 2.0 dataset. Challenge yourself across dozens of academic subjects in either a fast-paced game mode or comprehensive benchmark evaluation.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## ✨ Features

- 🎮 **Game Mode**: Race against AI in real-time quiz battles
- 📊 **Benchmark Mode**: Comprehensive model evaluation across all subjects
- 🎯 **Subject Selection**: Choose from 50+ academic subjects
- 🎮 **Gamepad Support**: Full PlayStation controller support (DualSense, PS4, PS5)
- ♿ **Accessibility**: High contrast mode and keyboard navigation
- 📈 **Progress Tracking**: Real-time scoring and performance metrics  
- 💾 **Resume Capability**: Continue evaluations from where you left off
- 🔄 **Dataset Prefetching**: Download subjects in advance for faster loading
- 🐛 **Debug Mode**: Detailed logging for troubleshooting
- 🎨 **Rich UI**: Beautiful terminal interface with progress bars and panels

## 🛠️ Installation

### Prerequisites

1. **Python 3.8+** installed on your system
2. **Local LLM Server** running (e.g., LM Studio, Ollama, or similar)

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd mmlu-redux-2.0
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start your LLM server:**
   - Default endpoint: `http://127.0.0.1:1234/v1/chat/completions`
   - Ensure your model supports chat completions API
   - Load a capable model (recommended: 7B+ parameters)

4. **Optional - Prefetch datasets:**
   ```bash
   python run_mmlu_r_3.py --prefetch
   ```

## 🚀 Usage

### Quick Start

Run the application and select your preferred mode:

```bash
python run_mmlu_r_3.py
```

### Command Line Options

```bash
# Prefetch all datasets (recommended first run)
python run_mmlu_r_3.py --prefetch

# Resume previous benchmark (skip completed subjects)
python run_mmlu_r_3.py --resume

# Set maximum AI thinking tokens
python run_mmlu_r_3.py -t 2048

# Enable high contrast mode for accessibility
python run_mmlu_r_3.py --high-contrast

# Enable debug logging
python run_mmlu_r_3.py --debug

# Combine options
python run_mmlu_r_3.py --resume --high-contrast -t 1024
```

## 🎮 Game Modes

### 🏁 Game Mode
- **Interactive Competition**: Race against the AI to answer questions
- **Subject Selection**: Choose from 50+ subjects (math, science, history, etc.)
- **Flexible Length**: Select 10, 15, or 20 questions per game
- **Real-time Thinking**: Watch the AI reason through problems
- **Scoring System**: Points for correct answers, penalties for wrong ones
- **Victory Celebrations**: Fun ASCII art for wins, losses, and ties

### 📊 Benchmark Mode
- **Comprehensive Evaluation**: Test AI across all available subjects
- **Progress Tracking**: Live updates with accuracy metrics
- **Resumable**: Continue evaluations across sessions
- **Detailed Logs**: JSON output with questions, answers, and reasoning
- **Performance Metrics**: Speed, accuracy, and thinking token usage

## 🎮 Gamepad Support

### Supported Controllers
- **PlayStation 5 DualSense**
- **PlayStation 4 DualShock 4**
- **Generic controllers with PlayStation layout**

### Button Mapping
- **□ (Square)**: Answer A
- **△ (Triangle)**: Answer B  
- **✕ (Cross)**: Answer C / Select / Continue
- **○ (Circle)**: Answer D
- **D-Pad/Analog Sticks**: Navigate menus
- **L1/R1**: Quit game

### Keyboard Controls
- **A, B, C, D**: Select answers
- **Arrow Keys**: Navigate menus
- **Enter**: Confirm selection

## 📚 Subjects Available

The MMLU-Redux 2.0 dataset includes subjects such as:
- **STEM**: Abstract Algebra, Anatomy, Astronomy, Biology, Chemistry, Computer Science
- **Humanities**: Philosophy, World Religions, Moral Scenarios
- **Social Sciences**: Econometrics, Sociology, Psychology, Political Science
- **Professional**: Business Ethics, Clinical Knowledge, Jurisprudence
- **And many more!**

## ⚙️ Configuration

### Environment Variables
```bash
# Set custom LLM endpoint
export LLM_ENDPOINT="http://your-server:port/v1/chat/completions"
```

### LLM Server Requirements
- **API Compatibility**: OpenAI-compatible chat completions endpoint
- **Streaming Support**: Required for real-time thinking display
- **Model Size**: 7B+ parameters recommended for good performance
- **Context Length**: 4K+ tokens recommended

## 🐛 Troubleshooting

### Common Issues

**Connection refused errors:**
```bash
# Check if your LLM server is running
curl http://127.0.0.1:1234/v1/models

# Verify the endpoint in your LLM server settings
export LLM_ENDPOINT="http://127.0.0.1:1234/v1/chat/completions"
```

**Gamepad not detected:**
- Ensure controller is connected and recognized by your OS
- Try reconnecting the controller
- Check pygame installation: `python -c "import pygame; pygame.init()"`

**Performance issues:**
- Reduce thinking tokens: `-t 512`
- Enable resume mode: `--resume`
- Prefetch datasets: `--prefetch`

**Display issues:**
- Try high contrast mode: `--high-contrast`
- Ensure terminal supports Unicode characters
- Resize terminal window for better layout

### Debug Mode

Enable detailed logging for troubleshooting:
```bash
python run_mmlu_r_3.py --debug
```
Check `mmlu_debug.log` for detailed execution information.

## 📁 Output Files

Results are saved in the `mmlu_runs/` directory:
- **`{subject}.jsonl`**: Benchmark results with questions, predictions, and reasoning
- **`mmlu_debug.log`**: Debug information (when `--debug` is used)

## 🤝 Contributing

Contributions welcome! Please feel free to submit pull requests or open issues for:
- Additional controller support
- New game modes
- UI improvements
- Bug fixes
- Performance optimizations

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Credits

- **Dataset**: MMLU-Redux 2.0 by Edinburgh DAWG
- **UI Framework**: Rich library for beautiful terminal interfaces
- **Input Handling**: Pygame for gamepad support
- **Creator**: @ryanmonsurate

## 🎯 Tips for Best Results

1. **Use a capable model**: 7B+ parameters recommended
2. **Stable connection**: Ensure reliable LLM server connectivity  
3. **Prefetch datasets**: Run `--prefetch` before first game session
4. **Adjust thinking tokens**: Balance between reasoning quality and speed
5. **Try different subjects**: Each has unique challenges and difficulty levels

---

**Ready to test your knowledge against artificial intelligence?** 🧠⚡🤖

Run `python run_mmlu_r_3.py` and find out if you're smarter than a com-puter!
