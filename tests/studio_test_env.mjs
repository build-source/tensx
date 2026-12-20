import { join } from 'node:path';

// Keep test servers away from the user's configuration and credentials.
export function studioTestEnv(root) {
  const env = { ...process.env, HOME: root, TENSX_HOME: join(root, 'home'),
    XDG_CONFIG_HOME: join(root, 'config'), XDG_DATA_HOME: join(root, 'data'),
    XDG_CACHE_HOME: join(root, 'cache') };
  delete env.TENSX_API_KEY;
  delete env.OPENAI_API_KEY;
  return env;
}
