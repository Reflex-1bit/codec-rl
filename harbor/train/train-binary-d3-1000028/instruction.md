# Lossless compression task: binary data

Write two Python programs that losslessly compress and decompress data of the same kind as the sample in `/app/data/sample.bin`
(65536 bytes, family `binary`).

- `/app/compress.py`:   `python compress.py <input_path> <output_path>`
- `/app/decompress.py`: `python decompress.py <input_path> <output_path>`
- Python standard library only, no network. Each file must be self-contained.
- `decompress(compress(x))` must equal `x` byte for byte, otherwise the file scores 0.
- You may put model tables or dictionaries in `decompress.py` or in `/app/assets/` (their size is charged to you).

## Scoring (hidden files)
Your programs are run on 2 NEW files from the same generator, which you never see. For each file the reward is
`min(1, 0.5 * ref / total)`, where `total` is the compressed size plus the size of `decompress.py` and `assets/`, and `ref` is the size
of the best of zlib-9, bz2-9 and lzma-9e on that file. Matching the best standard-library codec scores about 0.5; beating it scores more.
A failed round trip, a crash, a timeout (60 s per step) or no compression scores 0. The final reward is the mean over files.

Work in `/app`. Test your programs on the sample before you finish.
