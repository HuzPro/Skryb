import { useQuery } from "@tanstack/react-query";
import { Check, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { errorText } from "../lib/api";
import { copyText } from "../lib/platform";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { AgentSettings } from "../lib/types";
import { Row, Rows, Section } from "./parts";
import { Button } from "./ui/button";
import { Switch } from "./ui/switch";

const OFF: AgentSettings = { enabled: false, dictation_history: false };
/** "Copied." stays this long. */
const COPIED_MS = 2500;

/** Whether agents may read meetings, and dictations with them, and the config an agent needs to connect. */
export function AgentAccess() {
  const { settings, editSettings } = useStore();
  const setup = useQuery(queries.agentSetup);
  const [note, setNote] = useState({ text: "", error: false });
  useEffect(() => {
    if (!note.text || note.error) return;
    const timer = setTimeout(() => setNote({ text: "", error: false }), COPIED_MS);
    return () => clearTimeout(timer);
  }, [note]);
  if (!settings) return null;
  const draft = settings.draft.agents ?? OFF;
  const allowed = settings.saved.agents?.enabled ?? false;
  const edit = (change: Partial<AgentSettings>) => editSettings((current) => ({ ...current, agents: { ...(current.agents ?? OFF), ...change } }));
  const copy = async () => {
    try {
      if (!setup.data) throw new Error(setup.isError ? errorText(setup.error) : "Skryb hasn't said how to connect yet. Try again in a moment.");
      await copyText(setup.data.config_json);
      setNote({ text: "Copied.", error: false });
    } catch (error) {
      setNote({ text: errorText(error), error: true });
    }
  };
  const copied = Boolean(note.text) && !note.error;
  return (
    <Section title="Agents" note="Off unless you turn it on.">
      <Rows>
        <Row
          title="Let agents read my meetings"
          description="Coding agents you connect can read and search your meeting transcripts and notes, and save a summary into a meeting's folder. Nothing leaves this PC through Skryb itself."
        >
          <Switch aria-label="Let agents read my meetings" checked={draft.enabled} onCheckedChange={(enabled) => edit({ enabled })} />
        </Row>
        <Row title="Let them read my dictations too" description="The same agents can also read and search your dictation history. Needs the switch above.">
          <Switch
            aria-label="Let them read my dictations too"
            disabled={!draft.enabled}
            checked={draft.enabled && draft.dictation_history}
            onCheckedChange={(dictation_history) => edit({ dictation_history })}
          />
        </Row>
        <Row
          title="Connect an agent"
          description={
            <>
              {allowed ? "Paste this into your agent's MCP settings. It makes the agent run:" : "Turn on the first switch and save, then paste this into your agent's MCP settings. It makes the agent run:"}
              <code className="selectable mt-1 block font-mono text-[12px] break-all text-foreground">{setup.data?.command_line ?? (setup.isError ? errorText(setup.error) : "…")}</code>
            </>
          }
          error={note.error ? note.text : undefined}
        >
          {copied ? <span role="status" className="text-[12.5px] text-muted-foreground">{note.text}</span> : null}
          <Button variant="outline" data-track="copy-mcp-config" onClick={() => void copy()}>
            {copied ? <Check /> : <Copy />}
            Copy MCP config
          </Button>
        </Row>
      </Rows>
    </Section>
  );
}
