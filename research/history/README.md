# Earlier graduate projects

Two studies grew out of Xiaoyan He's 2023 observation that amplifying distant rows and columns can spoil a small output block. Each directory contains the paper, source, tests, recorded measurements, and course-project advisor reviews.

| Study | Question and result |
| --- | --- |
| [Where Strassen loses digits](where-strassen-loses-digits/) | Which entries suffer when the bottom rows of the left matrix and the rightmost columns of the right matrix grow? Exact references show how outside power-of-two scaling can recover accuracy on this family. |
| [The price of fewer products](the-price-of-fewer-products/) | How do the choice and order of bilinear schemes affect additions, error and runtime? The paper gives an ordering rule and tests its predictions with a compiled kernel and a tensor contraction. |

The [scalar scaling paper](../scalar-scaling/) supersedes the earlier interpretation of the wide-matrix accuracy experiment. Its control removes the imposed exterior grading and the gap of roughly 2,944 between two orders disappears. That observation led to a different question about internally imbalanced scalar products. The subsequent [block obstruction study](../block-obstructions/) asks what happens when many entries must share a single choice of coordinates.
