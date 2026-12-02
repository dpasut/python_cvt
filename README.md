# Centroidal Voronoi tessellation in Python

Spreads points evenly through a square, cube or higher-dimensional box. It does this by computing
a [centroidal Voronoi tessellation](https://en.wikipedia.org/wiki/Centroidal_Voronoi_tessellation)
(CVT) with k-means.

![Voronoi cells of 64 random points compared with a 64-point CVT](img/cvt.png)

A Voronoi tessellation splits space into cells, one per point, each holding everything closer to
that point than to any other. In a *centroidal* one, every point sits at the centre of mass of
its own cell. The result is the evenly spaced, honeycomb-like pattern on the right, instead of
the clumps and gaps of random points on the left. CVTs are used for mesh generation, sampling,
quantization and placing sensors.

## How it works

k-means clustering finds a CVT. The script fills the unit box with many uniformly random sample
points (100,000 by default) and clusters them with
[scikit-learn's `KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
Each step moves every centroid to the mean of the samples nearest to it, which is Lloyd's
algorithm for CVTs, approximated with samples. The cluster centres it converges to are the CVT
generators.

## Requirements

Python 3 with NumPy, scikit-learn 1.1 or later, and Matplotlib (for plotting):

```sh
pip install -r requirements.txt
```

## Usage

```sh
python cvt.py -c 64 -s 3
```

This finds 64 points in the unit square, using random seed 3 so the result can be repeated. The
points are written to `centroids_<count>_<dimensions>.dat`, here `centroids_64_2.dat`: one point
per line, with coordinates separated by spaces. That takes well under a second.

To plot a 2-D result:

```sh
python plot.py centroids_64_2.dat
```

Other dimensions work the same way:

```sh
python cvt.py -c 100 -d 3 -n 1000000    # 100 points in the unit cube, from 1 million samples
```

More samples give a more accurate tessellation, but take longer: the 3-D example above takes
about 8 seconds.

### Options

| Option | Meaning | Default |
|---|---|---|
| `-c`, `--centroids` | number of points | 7 |
| `-d`, `--dimensionality` | dimensions of the unit box | 2 |
| `-n`, `--numsamples` | random samples used to approximate the box | 100,000 |
| `-s`, `--random_seed` | seed for repeatable results | random |
| `-i`, `--iterations` | maximum k-means iterations | 100 |
| `-t`, `--tolerance` | convergence tolerance | 0.0001 |
| `-r`, `--restarts` | k-means runs with different starting points; the best is kept | 1 |
| `-a`, `--algorithm` | `lloyd` or `elkan` (Elkan's is often faster with few points) | `lloyd` |
| `-v`, `--verbose` | `1` to print k-means progress, and the mean and variance of the distances between points | 0 |

`python cvt.py -h` lists them too.

## License

[GPL-3.0](LICENSE)
