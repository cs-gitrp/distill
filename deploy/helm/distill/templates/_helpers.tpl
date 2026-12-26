{{- define "distill.name" -}}
{{ .Release.Name | trunc 40 | trimSuffix "-" }}
{{- end }}

{{- define "distill.labels" -}}
app.kubernetes.io/name: distill
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "distill.image" -}}
{{- with .Values.image }}
{{- .repository }}{{ if .digest }}@{{ .digest }}{{ else }}:{{ .tag | default $.Chart.AppVersion }}{{ end }}
{{- end }}
{{- end }}

{{- define "distill.podSecurity" -}}
automountServiceAccountToken: false
enableServiceLinks: false
securityContext:
  runAsNonRoot: true
  runAsUser: {{ .user }}
  runAsGroup: {{ .user }}
  fsGroup: {{ .user }}
  fsGroupChangePolicy: OnRootMismatch
  seccompProfile: {type: RuntimeDefault}
{{- end }}

{{- define "distill.containerSecurity" -}}
securityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: true
  capabilities: {drop: [ALL]}
{{- end }}

{{- /* An environment variable that holds a secret. Call with (list name ref) */ -}}
{{- define "distill.secretEnv" -}}
{{- $ref := index . 1 -}}
- name: {{ index . 0 }}
  valueFrom: {secretKeyRef: {name: {{ $ref.secret | quote }}, key: {{ $ref.key | quote }}}}
{{- end }}

{{- /* JSON for an environment variable. Kubernetes would fill in $(NAME), so no dollar sign is left in it */ -}}
{{- define "distill.json" -}}
{{- toJson . | replace "$" "\\u0024" | quote }}
{{- end }}

{{- /* Who may call, and where their requests go: the same for the server and the spares */ -}}
{{- define "distill.appsEnv" -}}
{{- $rows := list -}}
{{- range $i, $app := .Values.apps }}
{{- $row := dict "tenant" $app.tenant "name" $app.name "upstream" $app.upstream "keep" ($app.keep | default "metadata") -}}
{{- $_ := set $row "key_env" (printf "APP_%d_KEY" $i) -}}
{{- $_ := set $row "upstream_key_env" (printf "APP_%d_UPSTREAM_KEY" $i) -}}
{{- $_ := set $row "explicit_content" (ne $app.explicitContent false) -}}
{{- /* only the server's cache hears of deletions, so a spare has none */ -}}
{{- if and $app.cache (not $.spare) }}{{ $_ := set $row "cache" $app.cache }}{{ end -}}
{{- if hasKey $app "touches" }}{{ $_ := set $row "touches" $app.touches }}{{ end -}}
{{- $rows = append $rows $row -}}
{{- end -}}
- name: DISTILL_APPS
  value: {{ include "distill.json" $rows }}
{{ include "distill.secretEnv" (list "DISTILL_CODE_KEY" .Values.codeKey) }}
{{- range $i, $app := .Values.apps }}
{{ include "distill.secretEnv" (list (printf "APP_%d_KEY" $i) $app.key) }}
{{ include "distill.secretEnv" (list (printf "APP_%d_UPSTREAM_KEY" $i) $app.upstreamKey) }}
{{- end }}
{{- end }}

{{- define "distill.slices" -}}
{{- $rows := list -}}
{{- range $i, $slice := .Values.slices }}
{{- $student := omit $slice.student "key" -}}
{{- if $slice.student.key }}{{ $_ := set $student "key_env" (printf "SLICE_%d_KEY" $i) }}{{ end -}}
{{- $rows = append $rows (merge (dict "student" $student) (omit $slice "student")) -}}
{{- end -}}
{{ include "distill.json" $rows }}
{{- end }}

{{- /* What the schema can't see. The server checks the keys themselves once more when it starts */ -}}
{{- define "distill.check" -}}
{{- $keys := dict -}}
{{- $names := dict -}}
{{- range .Values.apps }}
{{- $ref := printf "%s/%s" .key.secret .key.key -}}
{{- if hasKey $keys $ref }}{{ fail (printf "apps %s and %s have the same key (%s): one would take the other's requests" (get $keys $ref) .name $ref) }}{{ end -}}
{{- $_ := set $keys $ref .name -}}
{{- $_ := set $names (printf "%s/%s" .tenant .name) true -}}
{{- end -}}
{{- range .Values.apps }}
{{- $app := .name }}
{{- with .readerKey }}
{{- if hasKey $keys (printf "%s/%s" .secret .key) }}{{ fail (printf "the readerKey of %s is an app's key: whoever has that could read what was recorded" $app) }}{{ end -}}
{{- end -}}
{{- with .trainerKey }}
{{- if hasKey $keys (printf "%s/%s" .secret .key) }}{{ fail (printf "the trainerKey of %s is an app's key: whoever has that could say that a model learned from nobody" $app) }}{{ end -}}
{{- end -}}
{{- end -}}
{{- with .Values.approverKey }}
{{- if hasKey $keys (printf "%s/%s" .secret .key) }}{{ fail "approverKey is an app's key: that app could approve its own model" }}{{ end -}}
{{- end -}}
{{- range .Values.slices }}
{{- if not (hasKey $names (printf "%s/%s" .tenant .app)) }}{{ fail (printf "slice %s is for %s/%s, and there is no such app" .task .tenant .app) }}{{ end -}}
{{- if and .card (not $.Values.cards.configMap) }}{{ fail (printf "slice %s has a card, and cards.configMap doesn't say where it is" .task) }}{{ end -}}
{{- end -}}
{{- end }}
