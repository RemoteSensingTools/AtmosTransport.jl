# Agent instruction files (see CONTRIBUTING.md, Agent Instructions): every
# AGENTS.md has a sibling CLAUDE.md that only imports it, the root AGENTS.md
# indexes every nested one, the AGENTS.md chain Codex reads stays under its byte
# cap, and the project skills live in .agents/skills with .claude/skills
# linking there.
using Test

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const AGENTS_FILE = "AGENTS.md"
const CLAUDE_FILE = "CLAUDE.md"
# The whole non-comment content of a CLAUDE.md.
const CLAUDE_IMPORT = "@AGENTS.md"
# The section of the root AGENTS.md that indexes the nested files.
const INDEX_HEADING = "## Directory Instructions"
# Codex concatenates the AGENTS.md files from the repository root down to its
# working folder and truncates at `project_doc_max_bytes`, 32 KiB by default.
const CODEX_PROJECT_DOC_MAX_BYTES = 32 * 1024
# Every agent reads the root file at every start.
const ROOT_AGENTS_MAX_LINES = 200
const SKILLS_FOLDER = joinpath(".agents", "skills")
const CLAUDE_SKILLS_LINK = joinpath(".claude", "skills")
# Skill names: lowercase words joined by hyphens, equal to the folder name.
const SKILL_NAME = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"

"Repository-relative folders (the root is `.`) holding `name`, outside hidden folders."
function folders_with(name::AbstractString)
    folders = String[]
    for (dir, subdirs, files) in walkdir(REPOSITORY_ROOT)
        filter!(s -> !startswith(s, ".") && s != "node_modules", subdirs)
        name in files && push!(folders, relpath(dir, REPOSITORY_ROOT))
    end
    return sort!(folders)
end

without_html_comments(text) = strip(replace(text, r"<!--.*?-->"s => ""))

"Folders of the AGENTS.md files linked from the root file's index section."
function indexed_folders(root_agents::AbstractString)
    after = split(read(root_agents, String), INDEX_HEADING; limit = 2)
    length(after) == 2 || return String[]
    section = first(split(after[2], "\n## "; limit = 2))
    targets = (m.captures[1] for m in eachmatch(r"\]\(([^)\s]*AGENTS\.md)\)", section))
    return sort!([normpath(dirname(t)) for t in targets])
end

"AGENTS.md files from the repository root down to `folder`."
function agents_chain(folder::AbstractString)
    parts = folder == "." ? String[] : splitpath(folder)
    chain = (joinpath(REPOSITORY_ROOT, parts[1:n]..., AGENTS_FILE) for n in 0:length(parts))
    return filter(isfile, collect(chain))
end

"Key-value lines between the leading `---` fences of a skill file."
function front_matter(path::AbstractString)
    lines = readlines(path)
    fields = Dict{String, String}()
    (isempty(lines) || lines[1] != "---") && return fields
    stop = something(findnext(==("---"), lines, 2), 1)
    for line in lines[2:stop-1]
        occursin(':', line) || continue
        key, value = split(line, ':'; limit = 2)
        fields[strip(key)] = strip(value)
    end
    return fields
end

const AGENTS_FOLDERS = folders_with(AGENTS_FILE)
const ROOT_AGENTS = joinpath(REPOSITORY_ROOT, AGENTS_FILE)

@testset "each AGENTS.md has a CLAUDE.md that only imports it" begin
    @test "." in AGENTS_FOLDERS
    @test folders_with(CLAUDE_FILE) == AGENTS_FOLDERS
    for folder in AGENTS_FOLDERS
        claude = joinpath(REPOSITORY_ROOT, folder, CLAUDE_FILE)
        @test isfile(claude) && without_html_comments(read(claude, String)) == CLAUDE_IMPORT
    end
end

@testset "the root AGENTS.md indexes exactly the nested ones" begin
    @test indexed_folders(ROOT_AGENTS) == filter(!=("."), AGENTS_FOLDERS)
end

@testset "AGENTS.md chains stay below the Codex byte cap" begin
    @test countlines(ROOT_AGENTS) <= ROOT_AGENTS_MAX_LINES
    for folder in AGENTS_FOLDERS
        bytes = sum(filesize, agents_chain(folder))
        bytes < CODEX_PROJECT_DOC_MAX_BYTES ||
            @info "AGENTS.md chain to $folder has $bytes bytes"
        @test bytes < CODEX_PROJECT_DOC_MAX_BYTES
    end
end

@testset "skills live in .agents/skills, linked from .claude/skills" begin
    link = joinpath(REPOSITORY_ROOT, CLAUDE_SKILLS_LINK)
    skills = joinpath(REPOSITORY_ROOT, SKILLS_FOLDER)
    @test islink(link) && !isabspath(readlink(link)) && realpath(link) == realpath(skills)
    names = filter(name -> isdir(joinpath(skills, name)), readdir(skills))
    @test !isempty(names)
    for name in names
        fields = front_matter(joinpath(skills, name, "SKILL.md"))
        @test occursin(SKILL_NAME, name) && get(fields, "name", "") == name
        @test !isempty(get(fields, "description", ""))
    end
end
