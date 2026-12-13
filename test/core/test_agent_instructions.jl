# Agent instruction files (see CONTRIBUTING.md, Agent Instructions): every
# AGENTS.md has a sibling CLAUDE.md with the same text, the root AGENTS.md
# indexes every nested one, the AGENTS.md chain Codex reads stays under its byte
# cap, and the project skills live in .agents/skills with .claude/skills
# serving the same files.
using Test
include(joinpath(@__DIR__, "..", "helpers", "repository_files.jl"))
using .RepositoryFiles: folders_with

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const AGENTS_FILE = "AGENTS.md"
# A symlink to the AGENTS.md beside it, or a copy where symlinks are not checked out.
const CLAUDE_FILE = "CLAUDE.md"
# The section of the root AGENTS.md that indexes the nested files (a whole line).
const INDEX_HEADING = "## Directory Instructions"
# A Markdown heading of level 1 or 2, which ends the index section.
const SECTION_HEADING = r"^#{1,2} "
# A Markdown link to an AGENTS.md file, optionally to an anchor in it.
const AGENTS_LINK = r"\]\(<?([^)\s#>]*AGENTS\.md)(?:#[^)\s>]*)?>?\)"
# Codex concatenates the AGENTS.md files from the repository root down to its
# working folder and truncates at `project_doc_max_bytes`, 32 KiB by default.
const CODEX_PROJECT_DOC_MAX_BYTES = 32 * 1024
# Every agent reads the root file at every start. Claude Code's memory guide
# (https://code.claude.com/docs/en/memory) asks to keep each instruction file
# under 200 lines, as longer files cost context and are followed less reliably.
const ROOT_AGENTS_MAX_LINES = 200
const SKILLS_FOLDER = joinpath(".agents", "skills")
# A symlink to SKILLS_FOLDER, or a copy of it where symlinks are not checked out.
const CLAUDE_SKILLS_FOLDER = joinpath(".claude", "skills")
# Skill names: lowercase words joined by hyphens, equal to the folder name.
const SKILL_NAME = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"

"Folders of the AGENTS.md files linked from the root file's index section."
function indexed_folders(root_agents::AbstractString)
    lines = readlines(root_agents)
    start = findfirst(line -> rstrip(line) == INDEX_HEADING, lines)
    start === nothing && return String[]
    stop = something(findnext(line -> occursin(SECTION_HEADING, line), lines, start + 1),
                     length(lines) + 1)
    section = join(lines[start+1:stop-1], '\n')
    return sort!([normpath(dirname(m.captures[1])) for m in eachmatch(AGENTS_LINK, section)])
end

"AGENTS.md files from the repository root down to `folder`."
function agents_chain(folder::AbstractString)
    parts = folder == "." ? String[] : splitpath(folder)
    chain = (joinpath(REPOSITORY_ROOT, parts[1:n]..., AGENTS_FILE) for n in 0:length(parts))
    return filter(isfile, collect(chain))
end

"Strip one pair of matching YAML quotes (`'...'` or `\"...\"`) around a value."
function unquote(value::AbstractString)
    length(value) >= 2 && first(value) == last(value) && first(value) in ('"', '\'') ||
        return value
    return value[nextind(value, 1):prevind(value, lastindex(value))]
end

"Key-value lines between the leading `---` fences of a skill file, values unquoted."
function front_matter(path::AbstractString)
    lines = readlines(path)
    fields = Dict{String, String}()
    (isempty(lines) || lines[1] != "---") && return fields
    stop = something(findnext(==("---"), lines, 2), 1)
    for line in lines[2:stop-1]
        occursin(':', line) || continue
        key, value = split(line, ':'; limit = 2)
        fields[strip(key)] = unquote(strip(value))
    end
    return fields
end

const AGENTS_FOLDERS = folders_with(REPOSITORY_ROOT, AGENTS_FILE)
const ROOT_AGENTS = joinpath(REPOSITORY_ROOT, AGENTS_FILE)

@testset "each AGENTS.md has a CLAUDE.md serving the same text" begin
    @test "." in AGENTS_FOLDERS
    @test folders_with(REPOSITORY_ROOT, CLAUDE_FILE) == AGENTS_FOLDERS
    for folder in AGENTS_FOLDERS
        claude = joinpath(REPOSITORY_ROOT, folder, CLAUDE_FILE)
        agents = joinpath(REPOSITORY_ROOT, folder, AGENTS_FILE)
        # Content, not `islink`: checkouts without symlinks hold a copy.
        same = isfile(claude) && read(claude) == read(agents)
        if !same
            # With `core.symlinks=false` git writes the link target as plain text.
            as_text = isfile(claude) && read(claude, String) == AGENTS_FILE
            @error "$(joinpath(folder, CLAUDE_FILE)) must be a symlink to the " *
                   "$AGENTS_FILE beside it" *
                   (as_text ? "; it holds the link target as text: clone with " *
                              "`git clone -c core.symlinks=true`" : "")
        end
        @test same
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

@testset "skills live in .agents/skills, served unchanged from .claude/skills" begin
    skills = joinpath(REPOSITORY_ROOT, SKILLS_FOLDER)
    served = joinpath(REPOSITORY_ROOT, CLAUDE_SKILLS_FOLDER)
    names = filter(name -> isdir(joinpath(skills, name)), readdir(skills))
    @test !isempty(names)
    for name in names
        fields = front_matter(joinpath(skills, name, "SKILL.md"))
        @test occursin(SKILL_NAME, name) && get(fields, "name", "") == name
        @test !isempty(get(fields, "description", ""))
        # Content, not `islink`: checkouts without symlinks hold a copy.
        for file in readdir(joinpath(skills, name))
            copy = joinpath(served, name, file)
            @test isfile(copy) && read(copy) == read(joinpath(skills, name, file))
        end
    end
end
