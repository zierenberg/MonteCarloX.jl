"""
    CheckpointSession

The checkpoint file and the objects [`checkpoint!`](@ref) serializes into it, read straight off
the session. `file` is reserved for the path, so no stored object may use that name.

```julia
ckpt = restore_checkpoint("run/ckpt.mcx")
ckpt.sys, ckpt.sampler, ckpt.sweep      # whatever was stored
ckpt.file                               # the path
```
"""
mutable struct CheckpointSession
    file::String
    _state::NamedTuple
end

function Base.getproperty(ckpt::CheckpointSession, name::Symbol)
    name === :file || name === :_state ? getfield(ckpt, name) : getfield(ckpt, :_state)[name]
end

"""
    init_checkpoint(file, state; kwargs...) -> CheckpointSession
    init_checkpoint(file; kwargs...)
    init_checkpoint(state; kwargs...)
    init_checkpoint(; kwargs...)

Create a session, make the parent directory, and write the first checkpoint. `kwargs` override
same-named fields of `state` for that snapshot. Without `file` the checkpoint goes to a temporary
directory; without `state` it starts empty.

```julia
ckpt = init_checkpoint("run/ckpt.mcx", (sys = sys, sampler = sampler, sweep = 0))
```
"""
function init_checkpoint(file::String, state::NamedTuple; kwargs...)
    mkpath(dirname(file))
    ckpt = CheckpointSession(file, state)
    checkpoint!(ckpt; kwargs...)
    return ckpt
end
init_checkpoint(file::String; kwargs...) = init_checkpoint(file, (;); kwargs...)
init_checkpoint(state::NamedTuple; kwargs...) =
    init_checkpoint(joinpath(mktempdir(), "ckpt.mcx"), state; kwargs...)
init_checkpoint(; kwargs...) = init_checkpoint(joinpath(mktempdir(), "ckpt.mcx"), (;); kwargs...)

"""
    checkpoint!(ckpt::CheckpointSession; kwargs...)

Serialize the stored objects to the checkpoint file, writing to a temporary file and moving it
into place so an interrupted write cannot corrupt the previous checkpoint. `kwargs` override
same-named fields, so `sweep = 100` advances the stored counter without mutating the tuple.
"""
function checkpoint!(ckpt::CheckpointSession; kwargs...)
    state = merge(getfield(ckpt, :_state), (; kwargs...))
    tmp = ckpt.file * ".tmp"
    open(tmp, "w") do io
        serialize(io, state)
    end
    mv(tmp, ckpt.file; force=true)
    return ckpt.file
end

"""
    restore_checkpoint(path::String) -> CheckpointSession

Deserialize a checkpoint file into a new [`CheckpointSession`](@ref), whose stored objects are
read off it directly.

```julia
ckpt  = restore_checkpoint("run/ckpt.mcx")
start = ckpt.sweep + 1
```
"""
function restore_checkpoint(path::String)
    state = open(path, "r") do io
        deserialize(io)
    end
    return CheckpointSession(path, state)
end

"""
    finalize!(ckpt::CheckpointSession)

Remove the checkpoint file. Call it once a run has completed so the checkpoint does not linger.
"""
function finalize!(ckpt::CheckpointSession)
    rm(ckpt.file; force=true)
    return nothing
end
