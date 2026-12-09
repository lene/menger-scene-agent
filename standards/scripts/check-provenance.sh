#!/bin/sh
# Provenance check (menger-toplevel#107). Canon lives in menger-toplevel; it is vendored
# byte-identical into the enrolled repos as standards/scripts/check-provenance.sh and run by their
# policy suite (scripts/suites/policy.sh), so in the pre-push hook and in CI. menger-toplevel
# runs it from its pre-commit hook and .github/workflows/provenance.yml. The format is
# documented in shared/standards/README.md.
#
# Every tracked binary asset (by extension, plus the vendored sources a repo lists in its
# PROVENANCE.yaml's `vendored:` section) must be covered by the `path` of at least one entry
# of PROVENANCE.yaml, and every entry must say where the thing came from. Run from anywhere
# inside the repo; exits 1 and prints every problem, 0 when the repo is clean. A repo without
# PROVENANCE.yaml and without any such file passes.
#
# YAML is read by a line-based awk reader, not a YAML library: nothing in the repos' hooks
# may depend on PyYAML being installed. The price is a restricted format, which the reader
# enforces: anything it does not understand is reported as an error, never skipped silently.
set -u

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "check-provenance: not inside a git repository" >&2; exit 2; }
FILE="$ROOT/PROVENANCE.yaml"
ASSET_EXTENSIONS='hdr|exr|png|jpg|jpeg|mp4|mkv|obj|ply|ttf|otf|wav'

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM
PARSED="$TMP/parsed"       # PATTERN / VENDORED / PROBLEM records from the YAML reader
TRACKED="$TMP/tracked"     # git ls-files
ASSETS="$TMP/assets"       # tracked files that need an entry
UNCOVERED="$TMP/uncovered"
STALE="$TMP/stale"         # PROBLEM records found after parsing
: > "$PARSED"

# Parses PROVENANCE.yaml and validates each entry. Prints tab-separated records:
#   PATTERN<TAB><path-or-glob of an entry>
#   VENDORED<TAB><path-or-glob listed under vendored:>
#   PROBLEM<TAB><message>
parse_provenance() {
  awk '
    function unquote(s,    first) {
      first = substr(s, 1, 1)
      if (length(s) >= 2 && (first == "\"" || first == sprintf("%c", 39)) && substr(s, length(s), 1) == first)
        s = substr(s, 2, length(s) - 2)
      return s
    }
    function is_hash(s) { return length(s) == 64 && s ~ /^[0-9a-fA-F]+$/ }
    function problem(msg) { print "PROBLEM\t" msg }
    function bad_line(why) { problem("line " NR ": " why ": " raw) }
    function set_field(key, val) {
      if (key in seen) { bad_line("duplicate key " key " in entry " n); return }
      seen[key] = 1
      if (val ~ /^[\[{|>]/) { bad_line("flow/multi-line YAML is not supported, use plain scalars"); return }
      if (val ~ /^[&*!]/) { bad_line("YAML anchors, aliases and tags are not supported"); return }
      if (key == "path") path = unquote(val)
      else if (key == "source") source = unquote(val)
      else if (key == "download_url") download = unquote(val)
      else if (key == "licence") licence = unquote(val)
      else if (key == "author") author = unquote(val)
      else if (key == "kind") kind = unquote(val)
      else if (key == "sha256") sha_inline = unquote(val)
      else if (key == "unverified" || key == "note") { }
      else bad_line("unknown key " key)
    }
    function start_entry(    i) {
      finish_entry()
      n++; in_entry = 1; in_sha = 0
      for (i in seen) delete seen[i]
      path = source = download = licence = author = kind = sha_inline = ""
      nhash = 0
    }
    function check_path(label, p) {
      if (p ~ /^(\.\/|\/)/) problem(label ": path must be repo-relative (no leading ./ or /): " p)
    }
    function finish_entry(    label, h) {
      if (!in_entry) return
      label = "entry " n (path != "" ? " (" path ")" : "")
      if (path == "") problem(label ": missing path")
      else { check_path(label, path); print "PATTERN\t" path }
      if (source == "") problem(label ": missing source")
      if (licence == "") problem(label ": missing licence")
      if (author == "") problem(label ": missing author")
      if (kind == "") problem(label ": missing kind")
      else if (kind !~ /^(asset|algorithm|reference|generated)$/)
        problem(label ": kind \"" kind "\" is not one of asset, algorithm, reference, generated")
      if (kind == "asset" && download != "" && sha_inline == "" && nhash == 0)
        problem(label ": kind asset with a download_url needs a sha256 (a hash, or a map of variant to hash)")
      if (sha_inline != "" && !is_hash(sha_inline))
        problem(label ": sha256 \"" sha_inline "\" is not 64 hex digits")
      for (h = 1; h <= nhash; h++)
        if (!is_hash(hashes[h]))
          problem(label ": sha256 of variant " variants[h] " is not 64 hex digits")
      in_entry = 0
    }
    { raw = $0
      sub(/\r$/, "")                      # CRLF files
      sub(/(^|[ \t]+)#.*$/, "")          # comments; a # inside a quoted value is not supported
      sub(/[ \t]+$/, "") }
    /^[ \t]*$/ { next }
    /^[^ \t]/ {
      finish_entry(); section = ""; in_sha = 0
      if ($0 == "entries:") section = "entries"
      else if ($0 == "vendored:") section = "vendored"
      else if ($0 == "entries: []" || $0 == "vendored: []") { }
      else bad_line("unknown top-level key (only entries: and vendored: exist)")
      next
    }
    section == "vendored" {
      if ($0 ~ /^  - /) { v = unquote(substr($0, 5)); check_path("vendored", v); print "VENDORED\t" v }
      else bad_line("expected \"  - <path>\" under vendored:")
      next
    }
    section == "entries" {
      if ($0 ~ /^  - [a-z_0-9]+:/) {
        start_entry()
        line = $0; sub(/^  - /, "", line)
        key = line; sub(/:.*/, "", key)
        val = line; sub(/^[a-z_0-9]+:[ \t]*/, "", val)
        set_field(key, val); in_sha = (key == "sha256" && val == "")
      } else if ($0 ~ /^    [a-z_0-9]+:/ && in_entry) {
        line = $0; sub(/^    /, "", line)
        key = line; sub(/:.*/, "", key)
        val = line; sub(/^[a-z_0-9]+:[ \t]*/, "", val)
        set_field(key, val); in_sha = (key == "sha256" && val == "")
      } else if ($0 ~ /^      [A-Za-z0-9_.-]+:[ \t]*[^ \t]/ && in_entry && in_sha) {
        line = $0; sub(/^      /, "", line)
        key = line; sub(/:.*/, "", key)
        val = line; sub(/^[A-Za-z0-9_.-]+:[ \t]*/, "", val)
        nhash++; variants[nhash] = key; hashes[nhash] = unquote(val)
      } else bad_line("unsupported YAML (see the format in shared/standards/README.md)")
      next
    }
    { bad_line("content outside entries: / vendored:") }
    END { finish_entry() }
  ' "$FILE"
}

[ -f "$FILE" ] && parse_provenance > "$PARSED"

: > "$STALE"
# quotepath=off: git would otherwise print non-ASCII names as quoted octal escapes. Names that
# still come out quoted (backslash, quote, control characters) cannot be matched: reported.
git -c core.quotepath=off -C "$ROOT" ls-files > "$TRACKED"
grep '^"' "$TRACKED" | while IFS= read -r _f; do
  printf 'PROBLEM\tunsupported file name, rename it: %s\n' "$_f"
done >> "$STALE"
grep -v '^"' "$TRACKED" > "$TMP/plain"; mv "$TMP/plain" "$TRACKED"
grep -iE "\\.($ASSET_EXTENSIONS)\$" "$TRACKED" > "$ASSETS" || true

# A PROVENANCE.yaml that is untracked or gitignored is honoured locally but absent in CI.
if [ -f "$FILE" ] && ! git -C "$ROOT" ls-files --error-unmatch PROVENANCE.yaml > /dev/null 2>&1; then
  printf 'PROBLEM\tPROVENANCE.yaml is not tracked by git (untracked or gitignored): CI would not see it\n' >> "$STALE"
fi

# True when $1 (a tracked path) matches any pattern of the given record type in $PARSED.
# Patterns are shell globs: * matches any characters, including /.
covered_by() {
  _file="$1"; _type="$2"
  while IFS="$(printf '\t')" read -r _t _pat; do
    [ "$_t" = "$_type" ] || continue
    [ "$_file" = "$_pat" ] && return 0   # literal names with glob characters, e.g. a[1].png
    # shellcheck disable=SC2254
    case "$_file" in $_pat) return 0 ;; esac
  done < "$PARSED"
  return 1
}

# Vendored sources named in PROVENANCE.yaml are assets too, and must exist.
while IFS="$(printf '\t')" read -r _t _pat; do
  [ "$_t" = "VENDORED" ] || continue
  _hit=0
  while IFS= read -r _f; do
    if [ "$_f" = "$_pat" ]; then _hit=1; printf '%s\n' "$_f" >> "$ASSETS"; continue; fi
    # shellcheck disable=SC2254
    case "$_f" in $_pat) _hit=1; printf '%s\n' "$_f" >> "$ASSETS" ;; esac
  done < "$TRACKED"
  [ "$_hit" -eq 1 ] || printf 'PROBLEM\tvendored: "%s" matches no tracked file\n' "$_pat" >> "$STALE"
done < "$PARSED"

sort -u "$ASSETS" -o "$ASSETS"
cat "$STALE" >> "$PARSED"
: > "$UNCOVERED"
while IFS= read -r _f; do
  covered_by "$_f" PATTERN || printf '%s\n' "$_f" >> "$UNCOVERED"
done < "$ASSETS"

STATUS=0
if grep -q '^PROBLEM' "$PARSED"; then
  echo "PROVENANCE.yaml has problems:" >&2
  grep '^PROBLEM' "$PARSED" | cut -f2- | sed 's/^/  /' >&2
  STATUS=1
fi
if [ -s "$UNCOVERED" ]; then
  echo "Tracked assets without a PROVENANCE.yaml entry ($(wc -l < "$UNCOVERED" | tr -d ' ')):" >&2
  sed 's/^/  /' "$UNCOVERED" >&2
  echo "Add an entry (source, licence, author, kind) whose path matches them; see shared/standards/README.md." >&2
  STATUS=1
fi

if [ "$STATUS" -eq 0 ]; then
  echo "Provenance OK: $(wc -l < "$ASSETS" | tr -d ' ') tracked asset(s) covered."
fi
exit "$STATUS"
