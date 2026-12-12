from collections import namedtuple


Agent = namedtuple('Agent', ['init_state', 'step', 'update', 'metric_names'])

# Stream-X also has obs norm: observe(agent_state, raw_obs) -> (norm_obs, agent_state)
StreamingAgent = namedtuple(
    'StreamingAgent', ['init_state', 'observe', 'step', 'update', 'metric_names']
)
