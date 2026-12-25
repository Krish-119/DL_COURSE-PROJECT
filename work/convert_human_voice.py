from pathlib import Path
import subprocess
import wave

from imageio_ffmpeg import get_ffmpeg_exe

source = Path('/mnt/c/Users/janag/Downloads/human voice.m4a')
output = Path('outputs/human voice.wav')
if not output.exists():
    subprocess.run([get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                    '-i', str(source), '-map', '0:a:0', '-c:a', 'pcm_s16le', str(output)], check=True)
with wave.open(str(output), 'rb') as audio:
    assert audio.getnframes() > 0 and audio.getsampwidth() == 2
    print(f'{output}: {audio.getnframes()/audio.getframerate():.2f}s, '
          f'{audio.getframerate()} Hz, {audio.getnchannels()} channel(s), 16-bit PCM')
