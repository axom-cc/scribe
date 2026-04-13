# shell.nix
{ pkgs ? import <nixpkgs> {} }:

# Create a Python environment that includes all the libraries your script needs.
let
  pythonWithPackages = pkgs.python3.withPackages (ps: [
    # Core transcription library
    ps.openai-whisper
    ps.torch
    # Libraries for interactivity
    ps.pyperclip       # For clipboard access
    ps.sounddevice     # For microphone recording
    ps.soundfile       # For saving temporary audio files
    ps.pynput          # For global hotkey listening
    ps.plyer           # For desktop notifications
  ]);
in

pkgs.mkShell {
  # These are the packages available in the shell environment
  buildInputs = [
    # The Python environment we defined above
    pythonWithPackages

    # System-level dependencies your script relies on
    pkgs.ffmpeg-full   # For whisper to process audio/video files
    pkgs.xclip         # For pyperclip to work on X11
    pkgs.libnotify     # For plyer to send desktop notifications
  ];
}
