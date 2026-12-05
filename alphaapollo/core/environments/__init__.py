# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os as _os

if _os.environ.get("SPATIAL_HARNESS_INFERENCE_ONLY") != "1":
    from alphaapollo.core.environments.env_manager import EnvironmentManagerBase, make_envs
else:
    def __getattr__(name):
        # Explicitly requesting training interfaces still imports the real implementation.
        if name in {"EnvironmentManagerBase", "make_envs"}:
            from importlib import import_module
            value = getattr(import_module("alphaapollo.core.environments.env_manager"), name)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
