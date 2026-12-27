import Link from "next/link";
import { MEDIA_BASE } from "@/lib/media";

// Manifest changes as clips get republished - always render fresh, no static shell.
export const instant = false;

async function getManifest() {
  const res = await fetch(`${MEDIA_BASE}/manifest.json`, { cache: "no-store" });
  if (!res.ok) throw new Error(`manifest.json: ${res.status}`);
  return res.json();
}

export default async function Home() {
  const { clips } = await getManifest();
  const sorted = [...clips].sort((a, b) =>
    a.stem.localeCompare(b.stem, undefined, { numeric: true })
  );

  return (
    <div className="wrap">
      <header>
        <h1>Volley Vision <span>/ gallery</span></h1>
        <div className="sub">{clips.length} clips</div>
      </header>
      <div className="grid">
        {sorted.map((c) => (
          <Link key={c.stem} href={`/clip/${c.stem}`} className="card">
            <div className="card-thumb">
              {c.has_thumb && (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={`${MEDIA_BASE}/clips/${c.stem}/thumb.jpg`} alt="" loading="lazy" />
              )}
            </div>
            <div className="card-body">
              <div className="card-stem">{c.stem}</div>
              <div className="card-meta">
                {c.has_rallies ? (
                  <span className="badge badge-on">
                    {c.n_rallies} {c.n_rallies === 1 ? "rally" : "rallies"}
                  </span>
                ) : (
                  <span className="badge">video only</span>
                )}
              </div>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
