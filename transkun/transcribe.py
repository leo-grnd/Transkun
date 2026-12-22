import argparse
import json
import os
import subprocess
import sys

from .Data import writeMidi
import torch
import moduleconf
import numpy as np
from .Util import computeParamSize


def runTool(command, path):
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True)
    except FileNotFoundError:
        raise RuntimeError("{} was not found. Reading audio requires ffmpeg, which includes it: "
                           "install it from https://ffmpeg.org and make sure it is in the PATH".format(command[0])) from None

    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise RuntimeError("cannot read {}: {}".format(path, message))

    return result.stdout


def readAudio(path,  normalize= True):
    """
    Read any audio format supported by ffmpeg.
    returns the sampling rate, and the samples as 16 bit audio with shape [nSample, nChannel]
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("audio file not found: {}".format(path))

    info = runTool(["ffprobe", "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate,channels", "-of", "json", "-i", path], path)
    streams = json.loads(info).get("streams")
    if not streams:
        raise RuntimeError("no audio in {}".format(path))

    fs = int(streams[0]["sample_rate"])
    nChannel = int(streams[0]["channels"])

    data = runTool(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0",
                    "-acodec", "pcm_s16le", "-f", "s16le", "-"], path)
    y = np.frombuffer(data, dtype="<i2").reshape(-1, nChannel)
    if len(y) == 0:
        raise RuntimeError("no audio in {}".format(path))

    if normalize:
        y =  np.float32(y)/2**15
    return fs, y


def main():

    pretrainedDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained")
    defaultWeight = os.path.join(pretrainedDir, "2.0.pt")
    defaultConf = os.path.join(pretrainedDir, "2.0.conf")

    argumentParser = argparse.ArgumentParser()
    argumentParser.add_argument("audioPath", help = "path to the input audio file")
    argumentParser.add_argument("outPath", help = "path to the output MIDI file")
    argumentParser.add_argument("--weight", default = defaultWeight, help = "path to the pretrained weight")
    argumentParser.add_argument("--conf", default = defaultConf, help = "path to the model conf")
    argumentParser.add_argument("--device", default = "cpu", nargs= "?", help = " The device used to perform the most computations (optional), DEFAULT: cpu")
    argumentParser.add_argument("--segmentHopSize", type=float, required=False, help = " The segment hopsize for processing the entire audio file (s), DEFAULT: the value defined in model conf")
    argumentParser.add_argument("--segmentSize", type=float, required=False, help = " The segment size for processing the entire audio file (s), DEFAULT: the value defined in model conf")

    args = argumentParser.parse_args()

    path = args.weight
    device = args.device
    audioPath = args.audioPath
    outPath = args.outPath

    # find these problems before the long computation
    if not os.path.isdir(os.path.dirname(os.path.abspath(outPath))):
        sys.exit("transkun: the output folder does not exist: {}".format(os.path.dirname(outPath)))

    try:
        fs, audio= readAudio(audioPath)
    except (OSError, RuntimeError) as e:
        sys.exit("transkun: {}".format(e))

    # TODO fix the conf
    confPath = args.conf

    confManager = moduleconf.parseFromFile(confPath)
    TransKun = confManager["Model"].module.TransKun
    conf = confManager["Model"].config


    checkpoint = torch.load(path, map_location = device)


    # conf = TransKun.Config()
    # conf.__dict__ = checkpoint['conf']

    model = TransKun(conf = conf).to(device)
    # print("#Param(M):", computeParamSize(model))


    if not "best_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"], strict=False)
    else:
        model.load_state_dict(checkpoint["best_state_dict"], strict=False)

    model.eval()


    torch.set_grad_enabled(False)


    if(fs != model.fs):
        import soxr
        audio = soxr.resample(
                audio,          # 1D(mono) or 2D(frames, channels) array input
                fs,      # input samplerate
                model.fs# target samplerate
)



    x = torch.from_numpy(audio).to(device)


    # options that are not given are left to the model, which knows its own defaults
    segmentOptions = {"stepInSecond": args.segmentHopSize, "segmentSizeInSecond": args.segmentSize}
    segmentOptions = {k: v for k, v in segmentOptions.items() if v is not None}

    try:
        notesEst = model.transcribe(x, discardSecondHalf=False, **segmentOptions)
    except ValueError as e:
        sys.exit("transkun: {}".format(e))

    outputMidi = writeMidi(notesEst)
    outputMidi.write(outPath)


if __name__ == "__main__":
    main()
