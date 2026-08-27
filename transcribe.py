import os
import sys
import argparse
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

import av
import ctranslate2
from faster_whisper import WhisperModel
from tqdm import tqdm

def get_device_info():
    if ctranslate2.get_cuda_device_count() > 0:
        return "cuda", "float16"
    return "cpu", "int8"

def clean_path(raw_path: str) -> str:
    path = raw_path.strip()
    while (path.startswith("'") and path.endswith("'")) or (path.startswith('"') and path.endswith('"')):
        path = path[1:-1].strip()
    path = os.path.expanduser(path)
    return os.path.abspath(path)

def has_audio_stream(file_path: str) -> bool:
    try:
        with av.open(file_path) as container:
            return len(container.streams.audio) > 0
    except Exception:
        return True

def main():
    parser = argparse.ArgumentParser(description="Transcrição de áudio e vídeo com Faster-Whisper")
    parser.add_argument("-i", "--input", dest="input_file", type=str, default=None)
    parser.add_argument("-m", "--model", dest="model_name", type=str, default="small")
    parser.add_argument("-l", "--language", dest="language", type=str, default=None)
    parser.add_argument("-o", "--output", dest="output_file", type=str, default=None)
    parser.add_argument("positional_input", nargs="*", default=[])

    args = parser.parse_args()

    input_path = args.input_file
    if not input_path and args.positional_input:
        input_path = " ".join(args.positional_input)

    if not input_path:
        sys.stderr.write("Erro: informe o arquivo de audio. Uso: wh -i <arquivo> ou wh <arquivo>\n")
        sys.exit(1)

    file_path = clean_path(input_path)

    if not os.path.isfile(file_path):
        sys.stderr.write(f"Erro: arquivo nao encontrado: {file_path}\n")
        sys.exit(1)

    if not has_audio_stream(file_path):
        sys.stderr.write(f"Erro: o arquivo '{os.path.basename(file_path)}' nao contem nenhuma faixa de audio para transcricao.\n")
        sys.exit(1)

    device, compute_type = get_device_info()
    sys.stderr.write(f"Dispositivo: {device} ({compute_type}) | Modelo: {args.model_name}\n")
    sys.stderr.write("Carregando modelo e iniciando transcricao...\n")

    model = WhisperModel(args.model_name, device=device, compute_type=compute_type)

    try:
        segments, info = model.transcribe(
            file_path,
            beam_size=5,
            language=args.language,
            vad_filter=True
        )
    except Exception as e:
        sys.stderr.write(f"Erro ao iniciar transcricao: {e}\n")
        sys.exit(1)

    total_duration = round(info.duration, 2) if info.duration else None

    if info.language:
        lang_prob = info.language_probability * 100 if info.language_probability else 0.0
        sys.stderr.write(f"Idioma detectado: {info.language} ({lang_prob:.1f}%) | Duracao: {total_duration}s\n")

    full_text = []

    try:
        if total_duration and total_duration > 0:
            with tqdm(
                total=total_duration,
                unit="s",
                desc="Transcrevendo",
                file=sys.stderr,
                dynamic_ncols=True,
                bar_format="{l_bar}{bar}| {n:.1f}/{total:.1f}s [{elapsed}<{remaining}, {rate_fmt}]"
            ) as pbar:
                for segment in segments:
                    text = segment.text.strip()
                    if text:
                        full_text.append(text)
                    progress_step = min(segment.end, total_duration) - pbar.n
                    if progress_step > 0:
                        pbar.update(progress_step)
                if pbar.n < total_duration:
                    pbar.update(total_duration - pbar.n)
        else:
            for segment in segments:
                text = segment.text.strip()
                if text:
                    full_text.append(text)
    except Exception as e:
        sys.stderr.write(f"Erro durante processamento do audio: {e}\n")
        sys.exit(1)

    output = " ".join(full_text).strip()
    if output:
        if args.output_file:
            out_path = clean_path(args.output_file)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(output + "\n")
            sys.stderr.write(f"Transcricao salva em: {out_path}\n")
        else:
            sys.stdout.write(output + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
