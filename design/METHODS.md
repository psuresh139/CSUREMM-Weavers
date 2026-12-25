# Exact identifiability from sensor records

## What rank means

For each block let $x$ be a legal assignment of visitors to slots, $T(x)$ a vector of co-use counts, and $q(x)>0$ a fixed base weight. Assume independent blocks with shared coefficients. The probability of an assignment is proportional to

$$q(x)\exp(\theta^\top T(x)).$$

Subtract the score of one reference assignment within each block. Stack the resulting rows into $D$. The log odds between an assignment and that reference change by the corresponding row times a parameter shift $h$. Therefore two parameters have identical laws exactly when $Dh=0$. The Fisher information has the same kernel because the variance of a score projection is zero exactly when that projection is constant. This is a finite instance of [exponential-family minimality](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf).

For new contrast rows $H$ and a basis matrix $N$ of the old kernel, the gain is $\mathrm{rank}(HN)$. Unknown nuisance columns $Z$ reduce target rank to $\mathrm{rank}([D,Z])-\mathrm{rank}(Z)$. Centering between blocks instead of within them can give spurious rank.

## Why a fifth visitor helps

Consider five visitors attending once each. All assignments to two slots of sizes two and three are legal. Each pair score records whether its members occupy the same side of a [uniform cut](https://doi.org/10.1016/j.dam.2014.05.032).

Let $w$ be weights on all ten pairs, $W$ their total and $d_i$ the weighted degree. When the first slot contains $i,j$, total within-slot weight equals

$$W-d_i-d_j+2w_{ij}.$$

A null direction makes this constant, so $2w_{ij}=d_i+d_j+c$. Summing over the four neighbors gives $2d_i=3d_i+2W+4c$. All degrees are equal and all weights are equal. Conversely constant weights always give four times that weight. Thus rank is nine. Any dependence on a proper subset extends by zero to the complete graph and must vanish. At least one effect must be anchored or excluded.

## Minimum panel cover

Let $S$ be missing edges with individually zero historical columns and all remaining columns independent. Enumerate subsets $B$ containing a fixed edge of $S$ and spanning at most five visitors. Use one plus the minimum cost for the remaining edges, with zero cost for the empty set. This works because a cover can assign each edge to one of its panels. Pad smaller panels with neutral visitors and check that no panel has ten missing pair effects. The solver finds a combinatorial cover. The demo independently verifies its rank.

The synthetic example has 18 missing-edge endpoints. At least four five-person panels are necessary. Four work, establishing optimality under free panel choice. Arbitrary combinations of participants may be impossible in field settings.

## Why structural rank is only the beginning

In repeated isolated two-plus-one windows the tested pair is together with probability 1/3 or 1/2 at weights one or two. With 242 independent windows per pair, classify as active at 101 or more co-uses. The exact binomial tails give a union bound below 5% for any mistake across twelve such labels. This illustrative calculation assumes known weights and fixed other effects. It does not calculate the sample size for the five-visitor design.
