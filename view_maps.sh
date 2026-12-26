#!/usr/bin/env bash
# List every saved map in the lab (newest = 1), open one, or delete it.
#   2D maps (maps/):             pit_map.yaml/.pgm/.png -> image viewer
#   3D maps (tools/d435i/maps/): <name>.db (+ .log)     -> rtabmap-databaseViewer (mining-ros image)
# A map is every file sharing a base name in the same folder.
#   ./view_maps.sh            interactive menu
#   ./view_maps.sh <number>   open that entry of the list directly
# Works from any directory; override the search folders with MAP_DIRS="dir1 dir2".
cd "$(dirname "$(readlink -f "$0")")" || exit 1
shopt -s nullglob

read -ra DIRS <<< "${MAP_DIRS:-maps tools/d435i/maps}"

list_maps() {
  MAPS=()
  local d f base seen=" " files=()
  for d in "${DIRS[@]}"; do
    files+=("$d"/*.yaml "$d"/*.pgm "$d"/*.png "$d"/*.db)
  done
  [ ${#files[@]} -eq 0 ] && return
  # newest file first; a map's position is set by its most recent file
  while IFS= read -r f; do
    base="${f%.*}"
    case "$seen" in *" $base "*) continue ;; esac
    seen+="$base "
    MAPS+=("$base")
  done < <(ls -t -- "${files[@]}")
}

map_kind() {
  if [ -f "$1.db" ]; then echo 3D; else echo 2D; fi
}

show_list() {
  list_maps
  echo
  if [ ${#MAPS[@]} -eq 0 ]; then
    echo "No maps in: ${DIRS[*]}"
    return
  fi
  printf "  %-3s %-4s %-40s %-9s %-17s %s\n" "#" "TYPE" "NAME" "SIZE" "DATE" "FILES"
  local i=1 base files newest size date exts
  for base in "${MAPS[@]}"; do
    files=("$base".*)
    newest="$(ls -t -- "${files[@]}" | head -n1)"
    size="$(du -ch -- "${files[@]}" | tail -n1 | cut -f1)"
    date="$(date -r "$newest" '+%Y-%m-%d %H:%M')"
    exts="$(for f in "${files[@]}"; do printf '%s ' "${f##*.}"; done)"
    printf "  %-3s %-4s %-40s %-9s %-17s %s\n" "$i" "$(map_kind "$base")" "$base" "$size" "$date" "$exts"
    i=$((i + 1))
  done
}

open_2d() {
  local base="$1" img=""
  if [ -f "$base.png" ]; then img="$base.png"
  elif [ -f "$base.pgm" ]; then img="$base.pgm"
  else echo "No image for $base."; return; fi
  echo "Opening $img"
  [ -f "$base.yaml" ] && { echo "--- $base.yaml ---"; cat "$base.yaml"; echo; }
  xdg-open "$img" >/dev/null 2>&1 &
}

open_3d() {
  local db="$1.db"
  if ! docker image inspect mining-ros >/dev/null 2>&1; then
    echo "Docker image 'mining-ros' not found. Build it with: docker build -t mining-ros tools/d435i"
    return
  fi
  xhost +local:docker >/dev/null 2>&1
  echo "Opening $db (close the viewer window to return)"
  docker run --rm \
    --net=host --gpus all \
    -e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$PWD/$(dirname "$db")":/ws \
    -u "$(id -u):$(id -g)" -e HOME=/tmp \
    mining-ros \
    bash -c "source /opt/ros/humble/setup.bash && rtabmap-databaseViewer /ws/$(basename "$db")"
}

open_map() {
  if [ "$(map_kind "$1")" = 3D ]; then open_3d "$1"; else open_2d "$1"; fi
}

delete_map() {
  local base="$1"
  local files=("$base".*)
  echo "This will permanently delete:"
  printf "  %s\n" "${files[@]}"
  read -rp "Type 'yes' to confirm: " ans
  if [ "$ans" = "yes" ]; then
    rm -f -- "${files[@]}"
    echo "Deleted."
  else
    echo "Cancelled."
  fi
}

valid_index() {
  [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -ge 1 ] && [ "$1" -le ${#MAPS[@]} ]
}

# direct mode: ./view_maps.sh 2
if [ -n "$1" ]; then
  list_maps
  if valid_index "$1"; then
    open_map "${MAPS[$(($1 - 1))]}"
    exit 0
  fi
  echo "No entry '$1'." >&2
  show_list >&2
  exit 1
fi

while true; do
  show_list
  echo
  echo "  <number>  open      d<number>  delete (e.g. d2)      q  quit"
  read -rp "> " choice
  case "$choice" in
    "") continue ;;
    q|Q) exit 0 ;;
    d[0-9]*)
      n="${choice#d}"
      if valid_index "$n"; then delete_map "${MAPS[$((n - 1))]}"; else echo "Invalid number."; fi ;;
    *)
      if valid_index "$choice"; then open_map "${MAPS[$((choice - 1))]}"; else echo "Invalid choice."; fi ;;
  esac
done
