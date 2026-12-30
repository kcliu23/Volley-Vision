import { notFound } from "next/navigation";
import { MEDIA_BASE, fetchJsonMaybe } from "@/lib/media";
import RallyPlayer from "./RallyPlayer";

// Rally/touch/stats JSON changes as clips get republished - always render fresh, no static shell.
export const instant = false;

export default async function ClipPage({ params }) {
  const { stem } = await params;
  const manifest = await fetchJsonMaybe("manifest.json");
  const entry = manifest?.clips.find((c) => c.stem === stem);
  if (!entry) notFound();

  const [rallies, touches, stats, ballPath, playerPath] = await Promise.all([
    entry.has_rallies ? fetchJsonMaybe(`clips/${stem}/rallies.json`) : null,
    entry.has_touches ? fetchJsonMaybe(`clips/${stem}/touches.json`) : null,
    entry.has_stats ? fetchJsonMaybe(`clips/${stem}/stats.json`) : null,
    entry.has_ball_path ? fetchJsonMaybe(`clips/${stem}/ball_path.json`) : null,
    entry.has_player_path ? fetchJsonMaybe(`clips/${stem}/player_path.json`) : null,
  ]);

  return (
    <RallyPlayer
      stem={stem}
      fps={entry.fps ?? 30}
      videoUrl={`${MEDIA_BASE}/clips/${stem}/ball3d.mp4`}
      viewerUrl={entry.has_viewer ? `${MEDIA_BASE}/clips/${stem}/ball3d_view.html` : null}
      rallies={rallies?.rallies ?? []}
      touches={touches?.touches ?? []}
      stats={stats}
      ballPath={ballPath ?? []}
      playerPath={playerPath ?? []}
    />
  );
}
