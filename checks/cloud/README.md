# Checks for averaging parallel transports

The [article](../../notes/cloud.tex) uses the planar transport from
[onewall](../../notes/onewall.tex) and the precision estimates in
[packet](../../notes/packet.tex). From the repository root, run the
following standard-library check under Python 3.10 or newer.

```sh
python -B -X utf8 checks/cloud/check_connectors.py
```

The check enumerates every height, slope pair and endpoint for
$1\le K\le8$, a total of 2,592 connectors. It counts edges with
both orientations identified. Each interchange in the sorting
argument is checked against the endpoint box and the unchanged
end vertices of its two-step subpath. The sorted word must reduce
to the direct vertical line.

The script also checks a model row on each planar copy, with
disjoint planar inputs and some edges shared with the connector
graphs. It compares an explicit average of edge multiplicities
with the sum of the three contributions to the final row. The
largest squared row in these finite examples is 17. The script
rejects optimized Python mode because it uses assertions.

These checks do not test the Wilson measure, justify asymptotic
bounds or establish the hypotheses on the limiting state.
