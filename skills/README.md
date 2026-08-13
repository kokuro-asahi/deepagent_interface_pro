# Skills

Place DeepAgents skills in this directory. Each skill must live in its own subdirectory and include a `SKILL.md` file whose `name` frontmatter matches the subdirectory name.

Example:

```text
skills/
  your-skill-name/
    SKILL.md
    scripts/
    references/
    assets/
```

The backend loads this directory by default through `AGENT_SKILLS_PATHS=skills`.
