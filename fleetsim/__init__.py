# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""A small discrete-event simulator for scheduling jobs on a GPU fleet with several GPU types.

Reading order: speeds (the assumption), cluster (who has room), simulator (time and events),
policies (the decisions), metrics, queueing and validate (the checks), trace and experiments (the data).
"""
