from graphviz import Digraph
from IPython.display import display, Image

# ==========================================
# MobileNetV2 Architecture Diagram
# Wide + Large Fonts + Readable
# ==========================================

g = Digraph("MobileNetV2_Architecture", format="png")

# General graph settings
g.attr(
    rankdir="TB",
    bgcolor="white",
    dpi="250",
    size="22,16!",
    ratio="fill",
    nodesep="0.65",
    ranksep="1.0",
    splines="ortho",
    pad="0.5",
    labelloc="t",
    label="MobileNetV2 Small Architecture",
    fontsize="30",
    fontname="Arial Bold"
)

# Node settings - LARGE TEXT
g.attr(
    "node",
    shape="box",
    style="rounded,filled",
    fontname="Arial Bold",
    fontsize="22",
    margin="0.35,0.25",
    penwidth="2"
)

# Edge settings
g.attr(
    "edge",
    fontname="Arial",
    fontsize="18",
    penwidth="2",
    arrowsize="1.3"
)

# ==========================================
# ROW 1: Input -> Early Feature Extraction
# ==========================================

with g.subgraph(name="cluster_row1") as row1:

    row1.attr(rank="same", style="invis")

    row1.node(
        "input",
        "Input Image\n64 x 64 x 3",
        fillcolor="#D9EAF7"
    )

    row1.node(
        "stem",
        "Stem\nConv + BN + ReLU6\n3 -> 16 channels",
        fillcolor="#DDEBF7"
    )

    row1.node(
        "stage1",
        "Stage 1\n1 Inverted Residual Block\n8 channels | 64 x 64",
        fillcolor="#E2F0D9"
    )

    row1.node(
        "stage2",
        "Stage 2\n2 Inverted Residual Blocks\n12 channels | 32 x 32",
        fillcolor="#E2F0D9"
    )

    row1.edge("input", "stem")
    row1.edge("stem", "stage1")
    row1.edge("stage1", "stage2")


# ==========================================
# ROW 2: Deeper Feature Extraction -> Output
# ==========================================

with g.subgraph(name="cluster_row2") as row2:

    row2.attr(rank="same", style="invis")

    row2.node(
        "stage3",
        "Stage 3\n2 Inverted Residual Blocks\n16 channels | 16 x 16",
        fillcolor="#E2F0D9"
    )

    row2.node(
        "stage4",
        "Stage 4\n2 Inverted Residual Blocks\n32 channels | 8 x 8",
        fillcolor="#E2F0D9"
    )

    row2.node(
        "stage5",
        "Stage 5\n1 Inverted Residual Block\n48 channels | 8 x 8",
        fillcolor="#E2F0D9"
    )

    row2.node(
        "head",
        "Head\n1 x 1 Conv + BN + ReLU6\n640 channels",
        fillcolor="#FFF2CC"
    )

    row2.node(
        "gap",
        "Global Average Pooling\n640 Features",
        fillcolor="#FCE4D6"
    )

    row2.node(
        "dropout",
        "Dropout\np = 0.2",
        fillcolor="#FCE4D6"
    )

    row2.node(
        "classifier",
        "Fully Connected Layer\n640 -> 10",
        fillcolor="#F4CCCC"
    )

    row2.node(
        "output",
        "Output\n10 Classes",
        fillcolor="#D9EAD3"
    )

    row2.edge("stage3", "stage4")
    row2.edge("stage4", "stage5")
    row2.edge("stage5", "head")
    row2.edge("head", "gap")
    row2.edge("gap", "dropout")
    row2.edge("dropout", "classifier")
    row2.edge("classifier", "output")


# Connect the two rows
g.edge("stage2", "stage3", minlen="2")


# ==========================================
# ROW 3: Inverted Residual Block Details
# ==========================================

with g.subgraph(name="cluster_block") as block:

    block.attr(
        label="Inside an Inverted Residual Block",
        fontsize="25",
        fontname="Arial Bold",
        style="rounded",
        color="#4472C4",
        penwidth="2"
    )

    block.attr(rank="same")

    block.node(
        "block_input",
        "Input",
        fillcolor="#D9EAF7"
    )

    block.node(
        "expansion",
        "Expansion\n1 x 1 Conv\nExpand Channels",
        fillcolor="#DDEBF7"
    )

    block.node(
        "depthwise",
        "Depthwise Convolution\n3 x 3 Conv\nBN + ReLU6",
        fillcolor="#E2F0D9"
    )

    block.node(
        "projection",
        "Projection\n1 x 1 Conv\nLinear Bottleneck",
        fillcolor="#FFF2CC"
    )

    block.node(
        "block_output",
        "Output",
        fillcolor="#D9EAD3"
    )

    block.edge("block_input", "expansion")
    block.edge("expansion", "depthwise")
    block.edge("depthwise", "projection")
    block.edge("projection", "block_output")

    # Residual connection
    block.edge(
        "block_input",
        "block_output",
        label="Residual Connection\n(if stride=1 and channels match)",
        style="dashed",
        color="#C00000",
        constraint="false",
        penwidth="2"
    )


# ==========================================
# Architecture information
# ==========================================

g.attr(
    label=(
        "MobileNetV2 Small | Input: 64x64x3 | "
        "Width Multiplier: 0.5 | Classes: 10 | "
        "Parameters: 89,546"
    ),
    fontsize="24"
)

# ==========================================
# Render and display
# ==========================================

output_path = "/kaggle/working/MobileNetV2_Wide_Readable"

g.render(
    output_path,
    cleanup=True
)

display(Image(filename=output_path + ".png"))

print("Diagram generated successfully!")
print("Saved at:", output_path + ".png")