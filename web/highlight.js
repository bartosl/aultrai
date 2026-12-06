/* Aultrai chat renderer: safe markdown + dependency-free syntax highlighting.
 *
 * Security invariant: every character that comes from the model is escaped
 * before it reaches innerHTML. The only markup this file emits is the markup
 * it creates itself (spans, links, buttons, code wrappers).
 *
 * Loaded before app.js and embedded by tools/build_webui.py. Also usable from
 * Node for tests (module.exports at the bottom).
 */
(function (global) {
  'use strict';

  /* ------------------------------------------------------------- escaping */

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function escRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function safeUrl(u) {
    const s = String(u == null ? '' : u).trim();
    if (!/^(?:https?:\/\/|mailto:)/i.test(s)) return false;
    // Browsers strip controls/tabs and decode entities in hrefs. We escaped
    // entities already, but reject anything that is not a single clean token.
    return !/[\s\u0000-\u001f\u007f]/.test(s);
  }

  /* ---------------------------------------------------------- language map */

  const C_KW = 'auto break case char const continue default do double else enum extern float for goto if inline int long register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while class namespace public private protected virtual override final template typename using new delete try catch throw constexpr noexcept bool true false nullptr this operator friend mutable explicit static_cast reinterpret_cast const_cast dynamic_cast wchar_t char8_t char16_t char32_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t size_t ssize_t NULL';
  const JAVA_KW = 'abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while var record sealed permits yield true false null';
  const CS_KW = 'abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using var virtual void volatile while async await yield record init get set value nameof when';
  const RUST_KW = 'as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while yield macro_rules';
  const GO_KW = 'break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var true false nil iota';
  const KOTLIN_KW = 'as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor delegate dynamic field file finally get import init param property receiver set setparam where actual abstract annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg';
  const SWIFT_KW = 'associatedtype class deinit enum extension fileprivate func import init inout internal let open operator private protocol public rethrows static struct subscript typealias var break case continue default defer do else fallthrough for guard if in repeat return switch where while as Any catch false is nil super self Self throw throws true try';
  const PHP_KW = 'abstract and array as break callable case catch class clone const continue declare default do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile eval exit extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield true false null';
  const RUBY_KW = 'alias and begin break case class def defined do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield require require_relative attr_accessor attr_reader attr_writer puts';
  const LUA_KW = 'and break do else elseif end false for function goto if in local nil not or repeat return then true until while';
  const SQL_KW = 'select from where insert into update delete create table drop alter add column index values set join inner left right outer full on as and or not null is in like between group by order having limit offset distinct union all case when then else end begin commit rollback transaction primary key foreign references unique default constraint cascade database schema view trigger procedure function returns declare if exists with recursive over partition window asc desc';
  const BASH_KW = 'if then else elif fi for while until do done case esac function in select time coproc return local export readonly declare typeset unset shift source alias break continue exit true false';
  const GENERIC_KW = 'abstract and as async await bool break byte case catch char class const continue crate data def default defer delete do double dyn else elif end enum event except explicit export extends extern false final finally float fn for foreach from func function go goto if impl implements import in init inner instanceof int interface is lambda let local long loop match mod module move mut namespace native new next nil no none not null object of on open operator or override package params pass private protected pub public raise readonly record ref register return self select short signed sizeof static struct super switch synchronized template then this throw throws trait true try type typeof union unsafe until use using val var virtual void volatile where while with yield';
  const PY_KW = 'and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case';
  const JS_KW = 'await break case catch class const continue debugger default delete do else export extends false finally for from function get if implements import in instanceof interface let new null of package private protected public return set static super switch this throw true try typeof undefined var void while with yield async';
  const TS_KW = JS_KW + ' abstract any as boolean declare enum keyof namespace never number object readonly string symbol type unknown';

  const LANGS = {
    python: { label: 'Python', file: 'snake.py', kw: PY_KW, line: '#', triple: true, at: true, backtick: false },
    javascript: { label: 'JavaScript', file: 'snippet.js', kw: JS_KW, line: '//', block: true, template: true },
    typescript: { label: 'TypeScript', file: 'snippet.ts', kw: TS_KW, line: '//', block: true, template: true },
    java: { label: 'Java', file: 'Main.java', kw: JAVA_KW, types: 'String Object Integer Long Double Float Boolean Byte Short Character List Map Set ArrayList HashMap HashSet Optional Stream System Math', line: '//', block: true, at: true },
    csharp: { label: 'C#', file: 'Program.cs', kw: CS_KW, types: 'String Int32 Int64 Double Boolean List Dictionary IEnumerable Task Console Math', line: '//', block: true, at: true, verbatim: true },
    rust: { label: 'Rust', file: 'main.rs', kw: RUST_KW, types: 'String str Vec Option Result Box Rc Arc HashMap HashSet i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char', line: '//', block: true, special: 'rust' },
    go: { label: 'Go', file: 'main.go', kw: GO_KW, types: 'string int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64 uintptr byte rune float32 float64 complex64 complex128 bool error any', line: '//', block: true },
    kotlin: { label: 'Kotlin', file: 'Main.kt', kw: KOTLIN_KW, types: 'String Int Long Double Float Boolean List MutableList Map Set Any Unit', line: '//', block: true, at: true },
    swift: { label: 'Swift', file: 'main.swift', kw: SWIFT_KW, types: 'String Int Double Float Bool Array Dictionary Set Optional', line: '//', block: true, at: true },
    php: { label: 'PHP', file: 'index.php', kw: PHP_KW, line: '//', block: true, special: 'php', backtick: false },
    ruby: { label: 'Ruby', file: 'script.rb', kw: RUBY_KW, line: '#', special: 'ruby' },
    lua: { label: 'Lua', file: 'script.lua', kw: LUA_KW, line: '--', luaBlock: true, special: 'lua' },
    sql: { label: 'SQL', file: 'query.sql', kw: SQL_KW, line: '--', block: true, ci: true },
    bash: { label: 'Bash', file: 'script.sh', kw: BASH_KW, line: '#', special: 'bash' },
    c: { label: 'C', file: 'main.c', kw: C_KW, line: '//', block: true },
    cpp: { label: 'C++', file: 'main.cpp', kw: C_KW + ' std string vector map unordered_map unique_ptr shared_ptr make_unique make_shared', line: '//', block: true },
    json: { label: 'JSON', file: 'data.json', special: 'json' },
    yaml: { label: 'YAML', file: 'config.yaml', kw: '', line: '#', special: 'yaml' },
    toml: { label: 'TOML', file: 'config.toml', kw: '', line: '#', special: 'toml' },
    dockerfile: { label: 'Dockerfile', file: 'Dockerfile', kw: '', line: '#', special: 'dockerfile', ci: true },
    makefile: { label: 'Makefile', file: 'Makefile', kw: '', line: '#', special: 'makefile' },
    ini: { label: 'INI', file: 'config.ini', kw: '', line: [';', '#'], special: 'ini' },
    html: { label: 'HTML', file: 'page.html', special: 'html', ci: true },
    xml: { label: 'XML', file: 'document.xml', special: 'html', ci: true },
    css: { label: 'CSS', file: 'styles.css', special: 'css' },
    markdown: { label: 'Markdown', file: 'notes.md', special: 'markdown' },
    text: { label: 'Text', file: 'notes.txt', plain: true },
    generic: { label: 'Code', file: 'notes.txt', kw: GENERIC_KW, line: ['//', '#'], block: true, template: true }
  };

  const ALIASES = {
    py: 'python', python: 'python', python3: 'python',
    js: 'javascript', javascript: 'javascript', mjs: 'javascript', cjs: 'javascript', node: 'javascript', jsx: 'javascript',
    ts: 'typescript', typescript: 'typescript', tsx: 'typescript',
    java: 'java',
    cs: 'csharp', csharp: 'csharp', 'c#': 'csharp', dotnet: 'csharp',
    rs: 'rust', rust: 'rust',
    go: 'go', golang: 'go',
    kt: 'kotlin', kts: 'kotlin', kotlin: 'kotlin',
    swift: 'swift',
    php: 'php',
    rb: 'ruby', ruby: 'ruby',
    lua: 'lua',
    sql: 'sql', mysql: 'sql', postgres: 'sql', postgresql: 'sql', sqlite: 'sql', plsql: 'sql',
    yml: 'yaml', yaml: 'yaml',
    toml: 'toml',
    dockerfile: 'dockerfile', docker: 'dockerfile', containerfile: 'dockerfile',
    make: 'makefile', makefile: 'makefile', mk: 'makefile', gnumake: 'makefile',
    ini: 'ini', cfg: 'ini', conf: 'ini',
    html: 'html', htm: 'html', xhtml: 'html', vue: 'html', svelte: 'html',
    xml: 'xml', svg: 'xml', xsl: 'xml', plist: 'xml',
    css: 'css', scss: 'css', sass: 'css', less: 'css',
    md: 'markdown', markdown: 'markdown', mdx: 'markdown',
    json: 'json', jsonc: 'json', json5: 'json',
    sh: 'bash', shell: 'bash', bash: 'bash', zsh: 'bash', console: 'bash', shellsession: 'bash',
    c: 'c', h: 'c',
    cpp: 'cpp', 'c++': 'cpp', cc: 'cpp', cxx: 'cpp', hpp: 'cpp', hh: 'cpp', hxx: 'cpp',
    text: 'text', txt: 'text', plain: 'text', plaintext: 'text'
  };

  const FILE_NAMES = {
    python: 'snake.py', java: 'Main.java', csharp: 'Program.cs', rust: 'main.rs',
    go: 'main.go', kotlin: 'Main.kt', swift: 'main.swift', php: 'index.php',
    ruby: 'script.rb', lua: 'script.lua', sql: 'query.sql', yaml: 'config.yaml',
    toml: 'config.toml', dockerfile: 'Dockerfile', makefile: 'Makefile',
    ini: 'config.ini', html: 'page.html', xml: 'document.xml', css: 'styles.css',
    markdown: 'notes.md', json: 'data.json', bash: 'script.sh', c: 'main.c',
    cpp: 'main.cpp', javascript: 'snippet.js', typescript: 'snippet.ts',
    text: 'notes.txt', generic: 'notes.txt'
  };

  function cleanTag(tag) {
    return String(tag == null ? '' : tag)
      .trim().toLowerCase()
      .replace(/^\{?\.?/, '')
      .replace(/\}?$/, '')
      .replace(/^language-/, '')
      .replace(/[^a-z0-9_+#.-]/g, '')
      .slice(0, 24);
  }

  function normLang(tag) {
    const t = cleanTag(tag);
    if (!t) return '';
    if (ALIASES[t]) return ALIASES[t];
    if (LANGS[t]) return t;
    return 'generic';
  }

  function langLabel(tag) {
    const t = cleanTag(tag);
    const id = normLang(t);
    if (id && id !== 'generic' && LANGS[id] && LANGS[id].label) return LANGS[id].label;
    return t || 'code';
  }

  /* --------------------------------------------------------- tokenizer core */

  const SPECIAL = {
    json: [
      ['"(?:\\\\.|[^"\\\\\\n])*"(?=\\s*:)', 'tok-key'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ['\\b(?:true|false|null)\\b', 'tok-key'],
      ['-?\\b\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b', 'tok-num']
    ],
    html: [
      ['<!--[\\s\\S]*?(?:-->|$)', 'tok-com'],
      ['<!\\[CDATA\\[[\\s\\S]*?(?:\\]\\]>|$)', 'tok-com'],
      ['<![A-Za-z][^>\\n]*>', 'tok-meta'],
      ['<\\/?[A-Za-z][\\w:.-]*', 'tok-tag'],
      ['\\/?>', 'tok-tag'],
      ['[A-Za-z_:][\\w:.-]*(?=\\s*=)', 'tok-attr'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str'],
      ['&[A-Za-z#][A-Za-z0-9]{1,12};', 'tok-num']
    ],
    css: [
      ['\\/\\*[\\s\\S]*?(?:\\*\\/|$)', 'tok-com'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str'],
      ['@[A-Za-z-]+', 'tok-meta'],
      ['[-A-Za-z]+(?=\\s*:)', 'tok-key'],
      ['#[0-9a-fA-F]{3,8}\\b', 'tok-num'],
      ['\\b\\d+(?:\\.\\d+)?(?:px|em|rem|%|vh|vw|vmin|vmax|s|ms|deg|fr|pt)?\\b', 'tok-num'],
      ['[A-Za-z-]+(?=\\()', 'tok-fn']
    ],
    markdown: [
      ['^ {0,3}(?:```|~~~)[^\\n]*', 'tok-meta'],
      ['^ {0,3}#{1,6}[ \\t]+[^\\n]*', 'tok-key'],
      ['^ {0,3}>[^\\n]*', 'tok-com'],
      ['^ {0,3}(?:[-*+]|\\d+[.)])[ \\t]+', 'tok-meta'],
      ['`[^`\\n]+`', 'tok-str'],
      ['\\*\\*[^*\\n]+\\*\\*|__[^_\\n]+__', 'tok-key'],
      ['\\[[^\\]\\n]*\\]\\([^)\\n]*\\)', 'tok-str'],
      ['<[^>\\n]+>', 'tok-tag']
    ],
    yaml: [
      ['^[ \\t]*(?:-[ \\t]+)?[A-Za-z0-9_./-]+(?=\\s*:)', 'tok-key'],
      ['^[ \\t]*-[ \\t]+', 'tok-meta'],
      ['&[A-Za-z0-9_-]+|\\*[A-Za-z0-9_-]+', 'tok-var'],
      ['\\b(?:true|false|null|yes|no|on|off)\\b', 'tok-key']
    ],
    toml: [
      ['^[ \\t]*\\[\\[?[^\\]\\n]+\\]\\]?', 'tok-key'],
      ['^[ \\t]*[A-Za-z0-9_.-]+(?=\\s*=)', 'tok-key'],
      ['\\b(?:true|false)\\b', 'tok-key'],
      ['\\d{4}-\\d{2}-\\d{2}(?:[T ][\\d:.+-]+)?', 'tok-num']
    ],
    dockerfile: [
      ['^[ \\t]*(?:FROM|RUN|CMD|LABEL|MAINTAINER|EXPOSE|ENV|ADD|COPY|ENTRYPOINT|VOLUME|USER|WORKDIR|ARG|ONBUILD|STOPSIGNAL|HEALTHCHECK|SHELL|AS)\\b', 'tok-key'],
      ['\\$\\{[^}\\n]+\\}|\\$[A-Za-z_][A-Za-z0-9_]*', 'tok-var']
    ],
    makefile: [
      ['^[^\\s:#=][^:=#\\n]*(?=:)', 'tok-fn'],
      ['^[ \\t]*[A-Za-z_][A-Za-z0-9_]*[ \\t]*(?=[:+?]?=)', 'tok-key'],
      ['\\$\\([^)\\n]+\\)|\\$\\{[^}\\n]+\\}|\\$[@<^?*]', 'tok-var'],
      ['^[ \\t]*(?:include|-include|sinclude|define|endef|ifeq|ifneq|ifdef|ifndef|else|endif|export|unexport|override|private|vpath)\\b', 'tok-meta']
    ],
    ini: [
      ['^[ \\t]*\\[[^\\]\\n]+\\]', 'tok-key'],
      ['^[ \\t]*[A-Za-z0-9_.-]+(?=\\s*[=:])', 'tok-key'],
      ['\\b(?:true|false|yes|no|on|off)\\b', 'tok-key']
    ],
    rust: [
      ['#!?\\[[^\\]\\n]*\\]', 'tok-meta']
    ],
    php: [
      ['<\\?php|\\?>', 'tok-meta'],
      ['\\$[A-Za-z_][A-Za-z0-9_]*', 'tok-var']
    ],
    ruby: [
      ['@@?[A-Za-z_][A-Za-z0-9_]*', 'tok-var'],
      [':[A-Za-z_][A-Za-z0-9_]*[?!]?', 'tok-meta']
    ],
    lua: [
      ['\\[\\[[\\s\\S]*?(?:\\]\\]|$)', 'tok-str']
    ],
    bash: [
      ['\\$\\{[^}\\n]+\\}|\\$[A-Za-z_][A-Za-z0-9_]*|\\$[0-9@*#?$!-]', 'tok-var']
    ]
  };

  function rulesFor(cfg) {
    if (cfg.plain) return null;
    const r = [];
    if (cfg.special && SPECIAL[cfg.special]) r.push(...SPECIAL[cfg.special]);
    if (cfg.block) r.push(['\\/\\*[\\s\\S]*?(?:\\*\\/|$)', 'tok-com']);
    if (cfg.luaBlock) r.push(['--\\[\\[[\\s\\S]*?(?:\\]\\]|$)', 'tok-com']);
    if (cfg.line) {
      const lines = Array.isArray(cfg.line) ? cfg.line : [cfg.line];
      r.push(['(?:' + lines.map(escRe).join('|') + ')[^\\n]*', 'tok-com']);
    }
    if (cfg.at) r.push(['^[ \\t]*@[A-Za-z_][\\w.]*', 'tok-meta']);
    if (cfg.triple) {
      r.push(['[rRbBuUfF]{0,2}"""[\\s\\S]*?(?:"""|$)', 'tok-str']);
      r.push(["[rRbBuUfF]{0,2}'''[\\s\\S]*?(?:'''|$)", 'tok-str']);
    }
    if (cfg.verbatim) r.push(['@?"(?:""|\\\\.|[^"\\\\\\n])*"', 'tok-str']);
    r.push(['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str']);
    r.push(["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str']);
    if (cfg.template) r.push(['`(?:\\\\[\\s\\S]|[^`\\\\])*`', 'tok-str']);
    else if (cfg.backtick) r.push(['`(?:\\\\.|[^`\\\\\\n])*`', 'tok-str']);
    r.push(['\\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\\d[\\d_]*(?:\\.[\\d_]+)?(?:[eE][+-]?[\\d_]+)?)[uUlLfFdDmMnN]*\\b', 'tok-num']);
    if (cfg.kw) r.push(['\\b(?:' + cfg.kw.trim().split(/\s+/).join('|') + ')\\b', 'tok-key']);
    if (cfg.types) r.push(['\\b(?:' + cfg.types.trim().split(/\s+/).join('|') + ')\\b', 'tok-type']);
    if (cfg.fn !== false) r.push(['\\b[A-Za-z_$][\\w$]*(?=\\s*\\()', 'tok-fn']);
    return r;
  }

  const reCache = new Map();

  function highlight(code, tag) {
    const src = String(code == null ? '' : code);
    const id = normLang(tag);
    const cfg = LANGS[id] || LANGS.generic;
    if (cfg.plain || !src) return esc(src);
    let compiled = reCache.get(id || 'generic');
    if (compiled === undefined) {
      const rules = rulesFor(cfg);
      compiled = {
        rules: rules.map(x => x[1]),
        re: new RegExp(rules.map((x, i) => '(?<g' + i + '>' + x[0] + ')').join('|'), cfg.ci ? 'gmi' : 'gm')
      };
      reCache.set(id || 'generic', compiled);
    }
    const re = compiled.re;
    re.lastIndex = 0;
    let out = '', last = 0, m;
    while ((m = re.exec(src))) {
      if (!m[0]) { re.lastIndex++; continue; }
      out += esc(src.slice(last, m.index));
      let cls = '';
      for (let i = 0; i < compiled.rules.length; i++) {
        if (m.groups['g' + i] !== undefined) { cls = compiled.rules[i]; break; }
      }
      out += cls ? '<span class="' + cls + '">' + esc(m[0]) + '</span>' : esc(m[0]);
      last = re.lastIndex;
    }
    out += esc(src.slice(last));
    return out;
  }

  /* ----------------------------------------------------------- filenames */

  function sanitizeFilename(name) {
    let n = String(name == null ? '' : name)
      .replace(/[\u0000-\u001f\u007f]/g, '')
      .replace(/[\\/:*?"<>|]/g, '_')
      .replace(/\s+/g, '_')
      .replace(/^[._-]+/, '')
      .slice(0, 64);
    if (!n || n === '.' || n === '..') return 'notes.txt';
    if (!/\.[A-Za-z0-9]{1,8}$/.test(n)) n += '.txt';
    return n;
  }

  const EXT_RE = 'py|c|cc|cpp|cxx|h|hpp|hh|js|mjs|cjs|jsx|ts|tsx|java|cs|rs|go|kt|kts|swift|php|rb|lua|sql|ya?ml|toml|html?|xhtml|svg|css|scss|less|json|sh|bash|zsh|xml|md|txt|ini|conf|cfg|dockerfile';

  function filenameFor(tag, code) {
    const id = normLang(tag);
    const lines = String(code == null ? '' : code).split(/\r?\n/);
    for (let i = 0; i < Math.min(lines.length, 3); i++) {
      const line = lines[i].trim();
      if (!line) continue;
      const cm = /^(?:\/\/+|#+|--+|;+|\/\*+|\*+)[ \t]*(.+?)[ \t]*(?:\*\/)?$/.exec(line);
      if (!cm) continue;
      const text = cm[1].trim();
      if (/^(?:Dockerfile|Makefile)$/i.test(text)) return text;
      const m = new RegExp('([A-Za-z0-9][A-Za-z0-9_.-]*\\.(?:' + EXT_RE + '))\\b', 'i').exec(text);
      if (m) return sanitizeFilename(m[1]);
      break;
    }
    return FILE_NAMES[id] || 'notes.txt';
  }

  /* -------------------------------------------------------------- markdown */

  function inline(raw) {
    const re = /`([^`\n]+)`|\*\*([^*\n]+?)\*\*|__([^_\n]+?)__|\[([^\]\n]{1,500})\]\(([^)\s]{1,2000})\)/g;
    let out = '', last = 0, m;
    while ((m = re.exec(raw))) {
      out += esc(raw.slice(last, m.index));
      if (m[1] !== undefined) {
        out += '<code>' + esc(m[1]) + '</code>';
      } else if (m[2] !== undefined) {
        out += '<b>' + esc(m[2]) + '</b>';
      } else if (m[3] !== undefined) {
        out += '<b>' + esc(m[3]) + '</b>';
      } else if (safeUrl(m[5])) {
        out += '<a href="' + esc(m[5]) + '" target="_blank" rel="noopener noreferrer">' + esc(m[4]) + '</a>';
      } else {
        out += esc(m[0]);
      }
      last = re.lastIndex;
    }
    out += esc(raw.slice(last));
    return out;
  }

  function codeBlock(code, tag) {
    const id = normLang(tag) || 'generic';
    const lang = id === 'generic' ? (cleanTag(tag) || '') : id;
    const label = langLabel(tag);
    const file = filenameFor(tag, code);
    return '<div class="code-block" data-lang="' + esc(lang || 'generic') + '">' +
      '<div class="code-head"><span class="code-lang">' + esc(label) + '</span>' +
      '<span class="code-actions">' +
      '<button type="button" class="code-btn code-copy" aria-label="Copy code">Copy</button>' +
      '<button type="button" class="code-btn code-dl" title="Download ' + esc(file) + '" aria-label="Download ' + esc(file) + '">Download</button>' +
      '</span></div>' +
      '<pre><code class="language-' + esc(lang || 'text') + '">' + highlight(code, tag) + '</code></pre></div>\n';
  }

  function md(text) {
    const src = String(text == null ? '' : text).replace(/\r\n?/g, '\n');
    const lines = src.split('\n');
    let out = '', i = 0, list = null;

    function closeList() {
      if (list) { out += '</' + list + '>\n'; list = null; }
    }

    while (i < lines.length) {
      const line = lines[i];
      const fm = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
      if (fm) {
        closeList();
        const fence = fm[1], ch = fence[0], len = fence.length;
        const tag = (fm[2].trim().split(/\s+/)[0] || '');
        const closeRe = new RegExp('^ {0,3}' + escRe(ch) + '{' + len + ',}[ \\t]*$');
        const code = [];
        let j = i + 1, closed = false;
        while (j < lines.length) {
          if (closeRe.test(lines[j])) { closed = true; break; }
          code.push(lines[j]);
          j++;
        }
        out += codeBlock(code.join('\n'), tag);
        i = closed ? j + 1 : j;
        continue;
      }
      if (!line.trim()) {
        closeList();
        out += '\n';
        i++;
        continue;
      }
      const h = /^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/.exec(line);
      if (h) {
        closeList();
        const n = h[1].length;
        out += '<h' + n + '>' + inline(h[2]) + '</h' + n + '>';
        i++;
        continue;
      }
      const ul = /^ {0,3}[-*+][ \t]+(.+)$/.exec(line);
      const ol = /^ {0,3}\d{1,9}[.)][ \t]+(.+)$/.exec(line);
      if (ul || ol) {
        const want = ul ? 'ul' : 'ol';
        if (list !== want) { closeList(); out += '<' + want + '>\n'; list = want; }
        out += '<li>' + inline((ul || ol)[1]) + '</li>\n';
        i++;
        continue;
      }
      closeList();
      out += inline(line) + '\n';
      i++;
    }
    closeList();
    return out;
  }

  /* --------------------------------------------------- copy / download UI */

  function legacyCopy(text) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.top = '-1000px';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      ta.setSelectionRange(0, ta.value.length);
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (e) {
      return false;
    }
  }

  function copyText(text) {
    const body = String(text == null ? '' : text);
    if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(body).then(function () { return true; }, function () { return legacyCopy(body); });
    }
    return Promise.resolve(legacyCopy(body));
  }

  function downloadCode(code, filename, mime) {
    const body = String(code == null ? '' : code);
    const blob = new Blob([body], { type: mime || 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = sanitizeFilename(filename);
    a.rel = 'noopener';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
  }

  function bindCodeActions(doc) {
    if (!doc || doc.__aulCodeActions) return;
    doc.__aulCodeActions = true;
    doc.addEventListener('click', function (e) {
      const target = e.target && e.target.closest ? e.target.closest('.code-copy,.code-dl') : null;
      if (!target) return;
      const block = target.closest('.code-block');
      const codeEl = block && block.querySelector('code');
      if (!codeEl) return;
      const code = codeEl.textContent;
      if (target.classList.contains('code-copy')) {
        copyText(code).then(function (ok) {
          const old = target.textContent;
          target.textContent = ok ? 'Copied' : 'Copy failed';
          target.classList.add('done');
          clearTimeout(target.__t);
          target.__t = setTimeout(function () {
            target.textContent = old;
            target.classList.remove('done');
          }, 1200);
        });
      } else {
        downloadCode(code, filenameFor(block.getAttribute('data-lang'), code));
      }
    });
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', function () { bindCodeActions(document); });
    } else {
      bindCodeActions(document);
    }
  }

  /* ---------------------------------------------------------------- export */

  const api = {
    esc: esc,
    safeUrl: safeUrl,
    md: md,
    highlight: highlight,
    codeBlock: codeBlock,
    filenameFor: filenameFor,
    sanitizeFilename: sanitizeFilename,
    langLabel: langLabel,
    normLang: normLang,
    copyText: copyText,
    downloadCode: downloadCode,
    bindCodeActions: bindCodeActions
  };
  global.AulRender = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
