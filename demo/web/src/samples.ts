// The workbench's sample texts: the page's one way to load them, shared
// by the Analyze tab's sample picker and the lessons' blocks.

export async function asset(path: string): Promise<Response> {
  const response = await fetch("/samples/" + path);
  if (!response.ok) throw new Error(`Could not load sample data (HTTP ${response.status}).`);
  return response;
}
