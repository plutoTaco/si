# Graphs & Graph Neural Networks (GNNs)

## 1. Intuition

Much of the world's data is **relational**: molecules are atoms joined by bonds, social networks are people joined by friendships, road maps are junctions joined by roads, recommendation data is users joined to items, and knowledge bases are entities joined by facts. Flattening that into a vector throws the structure away. A CNN expects a grid and an RNN expects a sequence; a graph has neither a fixed size nor a natural ordering of its nodes.

**Graph neural networks** learn directly on graphs. The core idea is simple: **every node repeatedly gathers information from its neighbors** and updates its own representation. After $k$ rounds, each node "knows" about its $k$-hop neighborhood.

Images (grids) and text (chains) are special cases of graphs, and a transformer is a GNN on a *fully connected* graph whose edge weights are computed by attention (§6).

## 2. Graph basics

A graph $G = (V, E)$ has $n$ nodes and a set of edges. Useful matrices:

| Object | Definition | Meaning |
|--------|-----------|---------|
| Adjacency $A \in \{0,1\}^{n\times n}$ | $A_{uv} = 1$ if there is an edge $u$–$v$ | Who is connected to whom (weighted graphs store weights) |
| Degree $D$ | Diagonal, $D_{vv} = \sum_u A_{vu}$ | How many neighbors each node has |
| Laplacian $L = D - A$ | | Measures how much a signal varies across edges: $x^\top L x = \sum_{(u,v)\in E}(x_u - x_v)^2$ |
| Normalized adjacency | $\hat A = \tilde D^{-1/2}\tilde A\,\tilde D^{-1/2}$, $\tilde A = A + I$ | Neighbor averaging with self-loops; the GCN propagation matrix |
| Node features $X \in \mathbb{R}^{n\times d}$ | One row per node | Atom type, user profile, text embedding... |

```mermaid
flowchart LR
    A((A)) --- B((B))
    A --- C((C))
    B --- C
    C --- D((D))
    D --- E((E))
```

For this 5-node graph, node C has degree 3 and neighbors {A, B, D}; E is 3 hops from A. Real graphs are huge and **sparse** (most pairs aren't connected), so they are stored as edge lists or sparse matrices, never as dense $n \times n$ arrays.

### Tasks on graphs

| Level | Task | Example |
|-------|------|---------|
| Node | Classify or regress each node | Fraud accounts, protein function, document topic in a citation network |
| Edge | Predict whether an edge exists or its type (link prediction) | Friend/item recommendation, drug–target interaction, knowledge-graph completion |
| Graph | Classify or regress a whole graph | Molecule toxicity or solubility, material stability |
| Generation | Produce new graphs | Molecule design |

### Permutation symmetry

Node order is arbitrary: relabeling the nodes must not change the answer. So GNN layers must be **permutation equivariant** (relabel inputs → outputs relabel the same way) and graph-level readouts must be **permutation invariant** (sum, mean or max over nodes). This is the graph equivalent of a CNN's translation equivariance ([05-convolutional-networks](05-convolutional-networks.md)).

## 3. Message passing: the core idea

Almost every GNN is an instance of the **message passing** framework ([Gilmer et al., 2017](https://arxiv.org/abs/1704.01212)):

```math
\mathbf{m}_v^{(l)} = \bigoplus_{u \in \mathcal{N}(v)} \phi\big(\mathbf{h}_v^{(l)}, \mathbf{h}_u^{(l)}, \mathbf{e}_{uv}\big), \qquad
\mathbf{h}_v^{(l+1)} = \psi\big(\mathbf{h}_v^{(l)}, \mathbf{m}_v^{(l)}\big)
```

- $\phi$ computes a **message** from each neighbor $u$ (optionally using edge features $\mathbf{e}_{uv}$)
- $\bigoplus$ **aggregates** messages with a permutation-invariant operation (sum, mean, max, attention-weighted sum)
- $\psi$ **updates** the node's state (an MLP, often with a residual connection)

```mermaid
flowchart LR
    subgraph ROUND["One message-passing layer, seen from node v"]
        direction LR
        U1["h_u1"] -->|"message φ"| AGG(("⊕ aggregate<br/>(sum / mean / max / attention)"))
        U2["h_u2"] -->|"message φ"| AGG
        U3["h_u3"] -->|"message φ"| AGG
        AGG --> UPD["update ψ<br/>(MLP + residual)"]
        HV["h_v"] --> UPD
        UPD --> HV2["h_v (next layer)"]
    end
```

Stacking $k$ layers gives each node a receptive field of its $k$-hop neighborhood. For graph-level tasks, a **readout** pools node states into one vector: $\mathbf{h}_G = \sum_v \mathbf{h}_v^{(K)}$ (or mean/max/attention pooling), followed by an MLP.

## 4. The main architectures

### GCN: graph convolutional network

[Kipf & Welling (2016)](https://arxiv.org/abs/1609.02907): average neighbor features (with self-loops and symmetric degree normalization), then apply a shared linear map and nonlinearity:

```math
H^{(l+1)} = \sigma\!\left(\tilde D^{-1/2}\,\tilde A\,\tilde D^{-1/2}\, H^{(l)}\, W^{(l)}\right)
```

One matrix multiply by the sparse $\hat A$ (aggregate) and one by the dense $W$ (transform). It came from **spectral graph theory**: eigenvectors of the Laplacian act like Fourier modes on the graph, and GCN is a cheap first-order approximation of a spectral filter (ChebNet, [Defferrard et al., 2016](https://arxiv.org/abs/1606.09375)).

### GraphSAGE

[Hamilton et al. (2017)](https://arxiv.org/abs/1706.02216): concatenate the node's own state with an aggregate of a **sampled** set of neighbors:

```math
\mathbf{h}_v' = \sigma\Big(W\,\big[\,\mathbf{h}_v \,\|\, \text{AGG}\{\mathbf{h}_u : u \in \text{sample}(\mathcal{N}(v))\}\big]\Big)
```

Neighbor sampling bounds cost per node, so it scales to graphs with billions of edges and generalizes to **unseen nodes** (inductive learning). Pinterest's PinSage recommender built on this idea ([Ying et al., 2018](https://arxiv.org/abs/1806.01973)).

### GAT: graph attention network

[Veličković et al. (2017)](https://arxiv.org/abs/1710.10903): learn **how much** each neighbor matters, with attention restricted to graph edges:

```math
\alpha_{vu} = \underset{u \in \mathcal{N}(v)}{\text{softmax}}\Big(\text{LeakyReLU}\big(\mathbf{a}^\top [W\mathbf{h}_v \,\|\, W\mathbf{h}_u]\big)\Big), \qquad
\mathbf{h}_v' = \sigma\Big(\sum_{u} \alpha_{vu}\, W\mathbf{h}_u\Big)
```

With multiple heads, this is transformer attention ([02-transformers/03](../02-transformers/03-attention.md)) masked to the graph's edges.

### GIN and expressive power

How well can a GNN tell two graphs apart? Message-passing GNNs are **at most as powerful as the 1-dimensional Weisfeiler–Lehman (1-WL) graph isomorphism test** ([Xu et al., 2018](https://arxiv.org/abs/1810.00826); [Morris et al., 2018](https://arxiv.org/abs/1810.02244)). The **Graph Isomorphism Network** reaches that bound by using **sum** aggregation (mean and max lose information about neighbor counts) followed by an MLP:

```math
\mathbf{h}_v' = \text{MLP}\Big((1+\epsilon)\,\mathbf{h}_v + \sum_{u\in\mathcal{N}(v)} \mathbf{h}_u\Big)
```

Some simple structures (for example, distinguishing one 6-cycle from two triangles) are invisible to 1-WL and hence to standard GNNs. Adding positional or structural encodings, or higher-order message passing, increases expressivity.

| Model | Aggregation | Strength |
|-------|------------|----------|
| GCN | Degree-normalized mean | Simple, fast, strong baseline |
| GraphSAGE | Sampled mean/max/LSTM + concat self | Scales to huge graphs; inductive |
| GAT | Learned attention over neighbors | Neighbors of different importance |
| GIN | Sum + MLP | Maximally expressive among message-passing GNNs |
| MPNN | General messages with edge features | Molecules, physics |

## 5. Why deep GNNs are hard

- **Over-smoothing**: each layer averages neighbors, so after many layers every node's representation converges to nearly the same vector and nodes become indistinguishable ([Li et al., 2018](https://arxiv.org/abs/1801.07606)). Most GNNs therefore use only 2–4 layers. Residual connections, normalization and jumping-knowledge connections help.
- **Over-squashing**: information from an exponentially growing neighborhood must squeeze through fixed-size vectors at bottleneck nodes, so long-range dependencies get lost ([Alon & Yahav, 2020](https://arxiv.org/abs/2006.05205)). Graph rewiring and global attention help.
- **Scale**: a 3-layer GNN on a social graph can touch millions of nodes per prediction ("neighborhood explosion"). Neighbor sampling, mini-batch subgraphs and graph partitioning address it.
- **Heterophily**: GCN-style averaging assumes neighbors are similar (homophily). On graphs where connected nodes tend to differ (e.g., fraudsters connecting to normal users), plain averaging hurts.

> Build it: [`code/11_gnn_numpy.py`](../code/11_gnn_numpy.py) trains a two-layer GCN from scratch with only 5% of nodes labeled, compares it to an MLP that ignores the edges, checks permutation equivariance and gradients, and measures over-smoothing as layers are added.

## 6. Graph transformers, and transformers as GNNs

A transformer layer is message passing on a **complete graph**: every token sends a message to every other token, attention weights decide the aggregation, and positional encodings tell the model the structure the complete graph lacks ([Joshi, "Transformers are Graph Neural Networks"](https://thegradient.pub/transformers-are-graph-neural-networks/)). Conversely, **graph transformers** apply global attention to graphs and inject structure through encodings:

- **Graphormer** ([Ying et al., 2021](https://arxiv.org/abs/2106.05234)): shortest-path distances and degrees as attention biases.
- **GPS** ([Rampášek et al., 2022](https://arxiv.org/abs/2205.12454)): combine a local message-passing layer with global attention in each block, plus Laplacian-eigenvector or random-walk positional encodings ([Dwivedi et al., 2021](https://arxiv.org/abs/2110.07875)).

Global attention fixes over-squashing at $O(n^2)$ cost, the same trade-off as long-context attention in LLMs.

```mermaid
flowchart LR
    G["Graph"] --> PE["+ structural / positional encodings<br/>(Laplacian eigenvectors, random walks, degrees)"]
    PE --> L["Local message passing<br/>(along edges)"]
    PE --> GA["Global attention<br/>(all node pairs)"]
    L --> SUM(("+"))
    GA --> SUM
    SUM --> MLP["MLP + residual + norm"] --> OUT["Node embeddings → readout → prediction"]
```

**Node embeddings without labels:** before GNNs, methods like DeepWalk ([Perozzi et al., 2014](https://arxiv.org/abs/1403.6652)) and node2vec ([Grover & Leskovec, 2016](https://arxiv.org/abs/1607.00653)) ran random walks over the graph and applied word2vec to the walk sequences, so nodes that co-occur on walks get nearby vectors. Graph-structured knowledge also has its own embedding methods (TransE and successors), covered in [09-rag/05-knowledge-graphs](../09-rag/05-knowledge-graphs.md).

## 7. Where GNNs matter

| Domain | Example |
|--------|---------|
| Drug discovery & chemistry | Molecular property prediction with message passing (Gilmer et al.); a directed MPNN helped discover the antibiotic halicin ([Stokes et al., 2020](https://www.cell.com/cell/fulltext/S0092-8674(20)30102-1)) |
| Materials | GNoME predicted hundreds of thousands of new stable crystal structures with GNNs ([Merchant et al., 2023](https://www.nature.com/articles/s41586-023-06735-9)) |
| Weather | GraphCast: GNN-based medium-range global weather forecasting ([Lam et al., 2022](https://arxiv.org/abs/2212.12794)) |
| Biology | Protein structure and interaction models reason over residue graphs and pairwise representations |
| Recommendation | User–item graphs (PinSage and successors) |
| Maps & logistics | Travel-time estimation in Google Maps ([Derrow-Pinion et al., 2021](https://arxiv.org/abs/2108.11482)) |
| Fraud & security | Transaction and account graphs; detecting coordinated rings |
| Knowledge graphs | Link prediction and reasoning over entity–relation graphs ([09-rag/05](../09-rag/05-knowledge-graphs.md)) |
| Physics & simulation | Learned simulators over particle and mesh graphs |

For LLM engineers, graphs show up most often as **knowledge graphs for retrieval**, as **code and dependency graphs** that coding agents navigate, and as the **proximity graphs** inside vector indexes like HNSW ([09-rag/01](../09-rag/01-retrieval-fundamentals.md)).

**Libraries**: [PyTorch Geometric](https://pyg.org/) ([Fey & Lenssen, 2019](https://arxiv.org/abs/1903.02428)), [DGL](https://www.dgl.ai/), [NetworkX](https://networkx.org/) for classic graph algorithms.

## Key resources

- ⭐ Stanford [CS224W: Machine Learning with Graphs](https://web.stanford.edu/class/cs224w/) (Leskovec)
- ⭐ Sanchez-Lengeling et al., [A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/) (Distill, 2021): the best visual introduction
- ⭐ Kipf & Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (2016)
- Hamilton, [Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) (free book, 2020)
- Bronstein et al., [Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges](https://arxiv.org/abs/2104.13478) (2021): CNNs, GNNs and transformers as one family
- Battaglia et al., [Relational inductive biases, deep learning, and graph networks](https://arxiv.org/abs/1806.01261) (2018)
- Xu et al., [How Powerful are Graph Neural Networks? (GIN)](https://arxiv.org/abs/1810.00826) (2018)

## Check yourself

1. Why must GNN layers be permutation equivariant, and graph readouts permutation invariant?
2. Write the GCN update and explain each factor of $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$.
3. Why does GIN use sum aggregation instead of mean?
4. What is over-smoothing, and why do most GNNs use only 2–4 layers?
5. In what sense is a transformer a GNN? What replaces the graph structure?
6. Pick a node-level, an edge-level and a graph-level task from your own domain.
