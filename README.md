# wh-transcribe

Transcritor local de arquivos de áudio e vídeo usando [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper).

O programa:

- transcreve arquivos de áudio e vídeo sem enviar o conteúdo para um serviço externo;
- usa GPU NVIDIA com CUDA e `float16` quando detecta CUDA disponível;
- usa CPU com `int8` quando não há GPU CUDA;
- detecta o idioma automaticamente, caso ele não seja informado;
- aplica filtro de atividade de voz (VAD) para ignorar trechos sem fala;
- exibe o progresso no terminal;
- imprime a transcrição na saída padrão ou salva o resultado em um arquivo `.txt`.

## Requisitos

- Python 3.13 ou superior;
- `uv` (recomendado) ou `pip`;
- um arquivo de áudio ou vídeo com pelo menos uma faixa de áudio.

Em uma máquina com GPU NVIDIA, também é necessário ter drivers CUDA compatíveis. O programa tenta detectar a GPU automaticamente; não é preciso escolher o dispositivo manualmente.

## Instalação

Com `uv`:

```bash
uv sync
```

Com `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Como usar

Informe o arquivo com `-i` ou passe-o diretamente como argumento:

```bash
uv run python transcribe.py -i audio.mp3
uv run python transcribe.py video.mp4
```

Por padrão, o modelo `small` é usado e o texto é escrito no terminal. Para salvar em arquivo:

```bash
uv run python transcribe.py -i audio.mp3 -o transcricao.txt
```

Para escolher outro modelo do Whisper:

```bash
uv run python transcribe.py -i audio.mp3 -m medium
```

Se você já souber o idioma do arquivo, informe o código ISO para evitar a detecção automática:

```bash
uv run python transcribe.py -i audio.mp3 -l pt
```

Na primeira execução, o Faster-Whisper pode baixar o modelo escolhido do Hugging Face. Os modelos maiores tendem a produzir melhores resultados, mas exigem mais memória e demoram mais para processar.

## Opções

| Opção | Descrição | Padrão |
| --- | --- | --- |
| `-i`, `--input` | Caminho do arquivo de entrada | obrigatório |
| `-m`, `--model` | Modelo Faster-Whisper, como `small` ou `medium` | `small` |
| `-l`, `--language` | Idioma da fala, como `pt`, `en` ou `es` | detecção automática |
| `-o`, `--output` | Arquivo `.txt` para salvar a transcrição | saída no terminal |

Para ver a ajuda diretamente no terminal:

```bash
uv run python transcribe.py --help
```

## Observações

- O caminho do arquivo pode conter espaços e ser informado entre aspas.
- Arquivos sem faixa de áudio são rejeitados antes do processamento.
- A transcrição gerada é texto corrido, sem timestamps.
- O resultado é salvo em UTF-8 quando a opção `--output` é usada.
