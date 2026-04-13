#!/usr/bin/env python3

import os
import sys
import argparse
import threading
import tempfile
import time
import warnings
import re
import subprocess
import shutil
import shlex
from typing import Optional, Union

# --- Suppress specific warnings ---
# Suppress the PyTorch FutureWarning about `weights_only` being default False.
# This is a known issue in the whisper library's usage of torch.load and is safe here.
warnings.filterwarnings("ignore", category=FutureWarning)

# --- Dependency Check ---
try:
    #import torch
    import whisper
    import pyperclip
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    from pynput import keyboard
    from plyer import notification
except ImportError as e:
    print(f"Error: A required library is missing: {e.name}")
    print("Please install all necessary dependencies by running:")
    print("pip install torch openai-whisper pyperclip numpy sounddevice soundfile pynput plyer")
    sys.exit(1)

# --- Configuration Constants ---
DEFAULT_MODEL = "base.en"
DEFAULT_LANGUAGE = "en"
SAMPLE_RATE = 16000  # Whisper requires 16kHz
CHANNELS = 1
DEFAULT_ACTIVATION_KEY = "scroll_lock"

# --- Global State for Session-based Features ---
SESSION_CLIPBOARD_CONTENT = ""

# --- Helper Classes ---

class LiveRecorder:
    """Manages the state and functionality for live audio recording."""
    def __init__(self, activation_key_name: str, device: Optional[int] = None):
        self.is_recording = False
        self.device = device
        self.activation_key_name = activation_key_name
        self.stream = None
        self.frames = []

        print(f"Hold '{self.activation_key_name.upper()}' to start and stop recording")

    def _callback(self, indata: np.ndarray, frames: int, time, status):
        """This is called (from a separate thread) for each audio block."""
        if status:
            print(f"Audio callback status: {status}", file=sys.stderr)
        if self.is_recording:
            self.frames.append(indata.copy())

    def start(self):
        """Starts the audio recording stream."""
        if self.is_recording:
            return
        
        self.frames = []
        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                device=self.device,
                channels=CHANNELS,
                dtype='int16',
                callback=self._callback
            )
            self.stream.start()
            self.is_recording = True
            #print("🔴")
            sys.stdout.write("🔴")
            sys.stdout.flush()
        except Exception as e:
            print(f"\nError starting audio stream: {e}", file=sys.stderr)
            sys.exit(1)

    def stop(self) -> Optional[str]:
        """Stops the recording and saves the audio to a temporary file."""
        if not self.is_recording:
            return None

        self.is_recording = False
        
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        if not self.frames:
            return None

        audio_data = np.concatenate(self.frames, axis=0)
        
        try:
            temp_fd, temp_path = tempfile.mkstemp(suffix=".wav")
            os.close(temp_fd)
            sf.write(temp_path, audio_data, SAMPLE_RATE)
            return temp_path
        except Exception as e:
            print(f"Error saving temporary audio file: {e}", file=sys.stderr)
            return None


# --- Core Functions ---

def handle_output(text: str, args: argparse.Namespace, is_live_mode: bool):
    """Handles the transcribed text based on user-provided flags."""
    global SESSION_CLIPBOARD_CONTENT
    
    if not text:
        if is_live_mode:
            try:
                notification.notify(title="Whisper", message="No speech detected.", app_name="Whisper CLI")
            except Exception: # Fallback for systems without a notification backend
                print("Whisper detected no speech.")
        else:
            print("Whisper detected no speech. Nothing to output.")
        return

    # ==========================================
    # --- VOICE COMMAND ROUTER (Fast Method) ---
    # ==========================================
    
    # Normalize text: lowercase and strip punctuation
    normalized_text = re.sub(r'[.,!?]', '', text.strip().lower())
    
    # Check if speech starts with an action word
    command_match = re.match(r'^(run|open|launch)\s+(.*)', normalized_text)
    
    if command_match:
        app_name = command_match.group(2)
        
        # --- DEFINE YOUR APP MAPPINGS HERE ---
        apps = {
            "firefox": "firefox",
            "web browser": "firefox",
            "browser": "firefox",
            "terminal": "xfce4-terminal --hide-menubar --hide-borders --hide-toolbar --hide-scrollbar", # change to your terminal
            "files": "caja",
            "file manager": "caja",
            "file browser": "caja",
            "discord": "firefox 'https://discord.com/channels/1237380669781315628/1237381036279730206'",

        }
        
        command_to_run = apps.get(app_name)
        launched = False
        msg = ""

        # 1. Try to launch from dictionary
        if command_to_run:
            try:
                # start_new_session=True detaches the process, acting like 'nohup'
                subprocess.Popen(shlex.split(command_to_run), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                launched = True
                msg = f"Launched: {app_name.title()}"
            except Exception as e:
                msg = f"Error launching {app_name}: {e}"
                
        # 2. Fallback: try executing exactly what was spoken if it exists in $PATH
        elif shutil.which(app_name.replace(" ", "")): 
            bin_name = app_name.replace(" ", "")
            try:
                subprocess.Popen([bin_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                launched = True
                msg = f"Launched fallback: {bin_name}"
            except Exception as e:
                msg = f"Error launching {bin_name}: {e}"
                
        # 3. Not found
        else:
            msg = f"App not recognized: '{app_name}'"
            
        print(f"\n⚙️ Voice Command Intercepted: {msg}")
        
        if is_live_mode:
            try:
                notification.notify(
                    title="Voice Command",
                    message=msg,
                    app_name="Whisper CLI"
                )
            except Exception:
                pass
                
        # Exit the function early so it doesn't type/clipboard the command!
        return
        
    # ==========================================
    # --- END VOICE COMMAND ROUTER           ---
    # ==========================================

    # --- Live Mode Output (Notifications and minimal terminal) ---
    if is_live_mode:
        output_message = ""
        if args.clipboard_append:
            separator = " " if SESSION_CLIPBOARD_CONTENT else ""
            SESSION_CLIPBOARD_CONTENT += separator + text
            pyperclip.copy(SESSION_CLIPBOARD_CONTENT)
            output_message = f"Appended to session clipboard ({len(SESSION_CLIPBOARD_CONTENT.split())} words)"
        
        elif args.paste:
            pyperclip.copy(text)
            time.sleep(0.1) # Give a moment for the clipboard to register
            try:
                kb_controller = keyboard.Controller()
                #kb_controller.type(text)
                with kb_controller.pressed(keyboard.Key.ctrl):
                    kb_controller.press('v')
                    kb_controller.release('v')
                output_message = "Pasted text."
            except Exception as e:
                output_message = f"Error pasting text: {e}"

        else: # Default: args.clipboard_replace
            pyperclip.copy(text)
            output_message = "Copied to clipboard."

        try:
            notification.notify(
                title="Transcription Complete",
                message=f"'{text[:40].strip()}...'\n{output_message}",
                app_name="Whisper CLI"
            )
        except Exception:
            print(f"\n✅ {output_message}: {text}")
        return

    # --- File Mode Output (Verbose terminal) ---

    print(text)

    if args.append_file:
        try:
            with open(args.append_file, 'a', encoding='utf-8') as f:
                f.write("\n\n" + text)
            print(f"✅ Appended to {args.append_file}")
        except IOError as e:
            print(f"Error: Could not append to file {args.append_file}: {e}", file=sys.stderr)
    elif args.output_file:
        try:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(text)
            print(f"✅ Saved to {args.output_file}")
        except IOError as e:
            print(f"Error: Could not write to file {args.output_file}: {e}", file=sys.stderr)
    else: # Default is clipboard for file mode as well
        try:
            pyperclip.copy(text)
            print("✅ Copied to clipboard.")
        except pyperclip.PyperclipException as e:
            print(f"Error: Could not copy to clipboard. Is a clipboard utility installed?\n{e}", file=sys.stderr)

def transcribe_audio(model: whisper.Whisper, audio_path: str, args: argparse.Namespace, is_live_mode: bool = False):
    """Transcribes a given audio file and handles the output."""
    try:
        # No spinner, transcription happens silently in the background
        result = model.transcribe(
            audio_path,
            language=args.language,
            #fp16=torch.cuda.is_available(),
            fp16=False,
            task=args.task
        )
        handle_output(result['text'].strip(), args, is_live_mode)
    except Exception as e:
        print(f"\nAn error occurred during transcription: {e}", file=sys.stderr)
    finally:
        if "tmp" in audio_path and os.path.exists(audio_path):
             os.remove(audio_path)
    print(result['text'])

def parse_activation_key(key_string: str) -> Union[keyboard.Key, keyboard.KeyCode]:
    """Parses a string into a pynput Key or KeyCode object."""
    key_string = key_string.lower()
    try:
        return getattr(keyboard.Key, key_string)
    except AttributeError:
        if len(key_string) != 1:
            raise ValueError(f"Invalid activation key: '{key_string}'. Must be a single character or a special key name (e.g., 'f9', 'ctrl_r').")
        return keyboard.KeyCode.from_char(key_string)

def run_live_mode(model: whisper.Whisper, args: argparse.Namespace, activation_key: Union[keyboard.Key, keyboard.KeyCode]):
    """Runs the interactive live recording mode."""
    recorder = LiveRecorder(device=args.mic_device, activation_key_name=args.activation_key)
    
    #print("🟢")

    def on_press(key):
        if key == activation_key and not recorder.is_recording:
            recorder.start()
        
    def on_release(key):
        if key == activation_key and recorder.is_recording:
            audio_path = recorder.stop()

            if audio_path:
                threading.Thread(target=transcribe_audio, args=(model, audio_path, args, True)).start()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    try:
        listener.join()
    except KeyboardInterrupt:
        print("\nExiting live mode.")
        if recorder.is_recording:
            recorder.stop()
        listener.stop()

def list_microphones():
    """Lists available audio input devices."""
    print("Available audio input devices:")
    try:
        devices = sd.query_devices()
        input_devices = [dev for dev in devices if dev['max_input_channels'] > 0]
        if not input_devices:
            print("No input devices found.")
            return
            
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                host_api_name = sd.query_hostapis(device['hostapi'])['name']
                print(f"  ID {device['index']}: {device['name']} ({host_api_name})")
    except Exception as e:
        print(f"Could not retrieve devices: {e}", file=sys.stderr)

# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser(
        description="A powerful CLI tool for audio transcription using Whisper.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        'source', nargs='?', default='live',
        help="The audio source to transcribe. Can be:\n"
             " - 'live': For real-time microphone recording (default).\n"
             " - A path to an audio/video file (e.g., '~/audio/meeting.mp3')."
    )

    output_group = parser.add_argument_group('Output Options')
    file_output_group = output_group.add_mutually_exclusive_group()
    file_output_group.add_argument(
        '-o', '--output-file', help="Save transcription to a new file (overwrites)."
    )
    file_output_group.add_argument(
        '-a', '--append-file', help="Append transcription to an existing file."
    )
    
    clipboard_actions_group = output_group.add_mutually_exclusive_group()
    clipboard_actions_group.add_argument(
        '--clipboard-replace', action='store_true',
        help="[Default] Copy transcription to clipboard, replacing previous content."
    )
    clipboard_actions_group.add_argument(
        '--clipboard-append', action='store_true',
        help="Append transcription to a running clipboard session for this tool."
    )
    clipboard_actions_group.add_argument(
        '--paste', action='store_true',
        help="Paste the transcription directly into the active window."
    )

    model_group = parser.add_argument_group('Whisper Model Options')
    model_group.add_argument(
        '-m', '--model', default=DEFAULT_MODEL,
        help=f"Whisper model to use (e.g., tiny, base, small, medium, large). Default: {DEFAULT_MODEL}"
    )
    model_group.add_argument(
        '-l', '--language', default=DEFAULT_LANGUAGE,
        help=f"Language for transcription (e.g., en, es, fr). 'None' for auto-detection. Default: {DEFAULT_LANGUAGE}"
    )
    model_group.add_argument(
        '--task', choices=['transcribe', 'translate'], default='transcribe',
        help="Task to perform: 'transcribe' or 'translate' to English. Default: transcribe"
    )

    live_group = parser.add_argument_group('Live Mode Options')
    live_group.add_argument(
        '--mic-device', type=int,
        help="Numeric ID of the microphone to use. Use '--list-mics' to see devices."
    )
    live_group.add_argument(
        '--activation-key', default=DEFAULT_ACTIVATION_KEY,
        help=f"Key to start/stop recording. Special keys (e.g., 'f9') or characters. Default: '{DEFAULT_ACTIVATION_KEY}'"
    )
    
    parser.add_argument(
        '--list-mics', action='store_true', help="List all available microphones and exit."
    )

    args = parser.parse_args()

    if args.list_mics:
        list_microphones()
        sys.exit(0)

    if not any([args.output_file, args.append_file, args.clipboard_append, args.paste]):
        args.clipboard_replace = True

    try:
        print(f"Loading Whisper model '{args.model}'...")
        #sys.stdout.flush()
        model = whisper.load_model(args.model)
        #sys.stdout.write('\r' + ' ' * 80 + '\r') # Clear the line
        #sys.stdout.flush()
        
        #device_type = "GPU" if torch.cuda.is_available() else "CPU"
        device_type = "CPU" 

        print(f"✅ Model '{args.model}' loaded on {device_type}.")
    except Exception as e:
        print(f"\nError loading Whisper model: {e}", file=sys.stderr)
        sys.exit(1)

    if args.source.lower() == 'live':
        try:
            activation_key = parse_activation_key(args.activation_key)
            run_live_mode(model, args, activation_key)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        if not os.path.exists(args.source):
            print(f"Error: File not found at '{args.source}'", file=sys.stderr)
            sys.exit(1)
        transcribe_audio(model, args.source, args, is_live_mode=False)

if __name__ == "__main__":
    main()
