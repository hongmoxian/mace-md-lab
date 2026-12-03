# Liquid-copper trajectories

The continuous archive contains the 108-atom liquid-copper trajectory at 1520 K (1 ns, fixed-density NVT). The replica archive contains twelve independent trajectories for the temperature and cell-size comparisons. Each run supplies unwrapped coordinates and the accompanying simulation records.

Run the [diffusion analysis](../README.md) directly on the two compressed archives. To check their contents against the published file hashes, run `sha256sum -c SHA256SUMS` in this directory. The [original liquid Cu workflow](https://github.com/hongmoxian/mlip-md-accel/blob/9eb54cb7b78b6d7efdf34bf3108709e4557ef1c3/protocols/liquid-copper.md) documents the equilibration, temperatures, replica seeds and production lengths.
