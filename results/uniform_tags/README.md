# Results with the first tag design (superseded)

These runs used the tag vectors (1, 1) and (1, -1) in every RoPE pair. The run in `baselines/` showed that two blocks
of values can change places without changing such a tag: it caught 51% of the harmful cases. The vectors now carry a
fixed pseudo-random sign for each pair. All detection and false-alarm runs were repeated, and the paper uses only the new ones.
