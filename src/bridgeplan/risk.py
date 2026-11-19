from bridgeplan.types import (
    POOR_STATES,
    BridgeTable,
    CohortModel,
    FloatArray,
    MarkovModel,
)


def pof(
    model: MarkovModel | CohortModel, bridges: BridgeTable, years: int
) -> FloatArray:
    steps = model.propagate(bridges, years)
    out: FloatArray = steps[:, :, :POOR_STATES].sum(axis=2)
    return out
