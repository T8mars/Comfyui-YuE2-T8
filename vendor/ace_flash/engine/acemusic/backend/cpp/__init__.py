"""C++ backend: the language model on llama.cpp, the DiT and audio decoder on ggml.

The models run in the two programs built from ``src/cpp/`` (``acemusic-lm``,
``acemusic-audio``). The workers here hold them as child processes and speak the same
protocol to the coordinator as the MLX and PyTorch workers; they need no array framework.
"""
