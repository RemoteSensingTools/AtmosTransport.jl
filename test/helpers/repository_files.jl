# The files of the repository checkout, for the checks of agent instructions and
# documentation (`core/test_agent_instructions.jl`, `core/test_documentation_links.jl`).
# In a git checkout the list comes from git, so ignored local folders never count
# and a tracked file in a dot-folder (`.github/AGENTS.md`) does; in a copy without
# git (a Pkg tarball) the folder tree is walked. Only Base and git are needed.
module RepositoryFiles

export repository_files, folders_with

# Folders a walk of the tree skips: version control, local agent state, and
# installed JavaScript packages.
const UNWALKED_FOLDERS = (".git", ".claude", "node_modules")

"""
    repository_files(root) -> Vector{String}

Repository-relative paths, separated by `/`, of the files under `root`. In a git
checkout these are the tracked files and the untracked ones that are not ignored
(`git ls-files --cached --others --exclude-standard`) that exist on disk; elsewhere
every file outside the folders named in `UNWALKED_FOLDERS`.
"""
function repository_files(root::AbstractString)
    if ispath(joinpath(root, ".git")) && Sys.which("git") !== nothing
        listed = read(`git -C $root ls-files -z --cached --others --exclude-standard`, String)
        files = unique!(filter!(!isempty, split(listed, '\0')))
        return sort!(String[f for f in files if isfile(joinpath(root, f))])
    end
    files = String[]
    for (dir, subdirs, names) in walkdir(root)
        filter!(!in(UNWALKED_FOLDERS), subdirs)
        for name in names
            push!(files, join(splitpath(relpath(joinpath(dir, name), root)), '/'))
        end
    end
    return sort!(files)
end

"""
    folders_with(root, name) -> Vector{String}

Repository-relative folders (the root is `"."`) holding a file called `name`.
"""
function folders_with(root::AbstractString, name::AbstractString)
    folders = String[]
    for file in repository_files(root)
        parts = split(file, '/')
        last(parts) == name || continue
        push!(folders, length(parts) == 1 ? "." : joinpath(parts[1:end-1]...))
    end
    return sort!(unique!(folders))
end

end # module RepositoryFiles
