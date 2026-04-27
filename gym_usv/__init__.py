from gymnasium import register

register(
    id='usv-asmc-v0',
    entry_point='gym_usv.envs:UsvAsmcEnv'
)

register(
    id='usv-asmc-advanced-v0',
    entry_point='gym_usv.envs.usv_asmc_env_advanced:UsvAsmcEnvAdvanced',
)

register(
    id='usv-pid-v0-2thrust',
    entry_point='gym_usv.envs.usv_pid_env_2thrust:UsvPidEnv2thrust',
)

register(
    id='usv-pid-v0',
    entry_point='gym_usv.envs:UsvPidEnv'
)

register(
    id='usv-asmc-ye-int-v0',
    entry_point='gym_usv.envs:UsvAsmcYeIntEnv'
)

register(
    id='usv-asmc-ca-v0',
    entry_point='gym_usv.envs:UsvAsmcCaEnv',
    max_episode_steps=5000,
)

register(
    id='usv-simple',
    entry_point='gym_usv.envs:UsvSimpleEnv',
    max_episode_steps=500,
)

register(
    id='usv-asmc-simple',
    entry_point='gym_usv.envs:UsvSimpleASMCEnv',
    max_episode_steps=1000
)

register(
    id='usv-aitsmc-simple',
    entry_point='gym_usv.envs:UsvSimpleAITSMCEnv',
    max_episode_steps=150
)