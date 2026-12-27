// R2 public dev URL has no CORS headers - every JSON fetch here must run server-side
// (Server Components), never in client code. The <video> element is exempt from CORS.
export const MEDIA_BASE = "https://pub-8d906caad6614dc3aac5b35f8d09bfa3.r2.dev";

export async function fetchJsonMaybe(path) {
  const res = await fetch(`${MEDIA_BASE}/${path}`, { cache: "no-store" });
  if (!res.ok) return null;
  return res.json();
}
