# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 PahaKush

"""Стековая машина 1C++. При выходе из метода проверяет баланс стеков значений, циклов и обработчиков."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from . import runtime as rt
from .bytecode import ExpressionCode, MethodInfo, Program, compile_expression
from .clock import Clock
from .lexer import EVALUATE_WORDS, EXECUTE_WORDS
from .platform_data import global_write_error
from .runtime import to_vm as to_vm
from .runtime_base import CallError, VMError
from .scheduler import Notification, PendingTask, Scheduler
from .storage import MemoryFiles, active_vm

if TYPE_CHECKING:
    from .http_transport import HTTPScenario

MAX_DEPTH = 1000
DEFAULT_MAX_STEPS = 2_000_000


class StepLimit(rt.EmulatorLimit):
    """Исчерпан бюджет инструкций текущей ВМ."""


class Cell:
    __slots__ = ("value",)

    def __init__(self, value=None):
        self.value = value


@dataclass
class PropRef:
    obj: object
    name: str


@dataclass
class IdxRef:
    obj: object
    key: object


@dataclass
class TmpRef:
    index: int


class RefCell(Cell):
    """Передача по ссылке. Изменения параметра сразу видны в свойстве или элементе коллекции."""

    __slots__ = ("ref",)

    def __init__(self, ref: PropRef | IdxRef):
        self.ref = ref  # Cell.__init__ не вызывается: value здесь — свойство, а не слот

    @property
    def value(self):
        r = self.ref
        return rt.get_prop(r.obj, r.name) if isinstance(r, PropRef) else rt.get_index(r.obj, r.key)

    @value.setter
    def value(self, v) -> None:
        r = self.ref
        if isinstance(r, PropRef):
            rt.set_prop(r.obj, r.name, v)
        else:
            rt.set_index(r.obj, r.key, v)


class GlobalCell(Cell):

    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name  # Cell.__init__ не вызывается: значение — свойство глобального контекста, а не слот

    @property
    def value(self):
        obj = rt.GLOBAL_OBJECTS.get(self.name.lower())
        if obj is None:
            raise rt.EmulatorLimit(f"свойства глобального контекста {self.name} в эмуляторе нет — запустите программу "
                                   f"в 1С или в OneScript (--engine oscript)")
        return obj

    @value.setter
    def value(self, v) -> None:
        raise rt.OneCError(global_write_error(self.name))


@dataclass
class Frame:
    method: MethodInfo | None
    cells: list[Cell]
    return_pc: int
    push_result: bool
    stack_base: int
    tmp_base: int
    handler_base: int
    error_base: int = 0
    ret: object = None
    line: int = 0  # последняя LineNum в этом кадре — строка исходника 1C++
    col: int = 0
    expression: ExpressionCode | None = None
    promise: rt.Promise | None = None


@dataclass
class Handler:
    addr: int
    frames: int
    stack: int
    tmp: int
    errors: int  # глубина стека ошибок на входе в Попытка


@dataclass
class Continuation:
    """Кадр после Ждать. Позиции обработчиков и временных ячеек отсчитываются от начала кадра."""
    frame: Frame
    pc: int
    awaited: object
    stack: list
    tmp: list
    handlers: list[Handler]
    errors: list[rt.ErrorInfo]


class VM:
    def __init__(self, program: Program, max_steps: int | None = DEFAULT_MAX_STEPS, *, env: rt.RuntimeEnv | None = None,
                 clock: Clock | None = None, files: MemoryFiles | None = None, http: HTTPScenario | None = None,
                 on_async_error: Callable[[rt.ErrorInfo], None] | None = None):
        """max_steps ограничивает число операций. None снимает ограничение."""
        self.p = program
        self.env = env if env is not None else rt.RuntimeEnv()
        self.clock = clock if clock is not None else Clock()
        self.files = files if files is not None else MemoryFiles()
        self.http = http.start() if http is not None else None
        self.stack: list = []
        self.tmp: list[Cell] = []
        self.frames: list[Frame] = []
        self.handlers: list[Handler] = []
        self.messages: list[str] = []
        # ОписаниеОшибки() возвращает ошибку текущего обработчика. После вложенной
        # Попытки снова видна внешняя ошибка, за пределами обработчиков строка пуста.
        self.errors: list[rt.ErrorInfo] = []
        self.module_cells = [Cell() for _ in program.main_locals]
        self.builtins = rt.make_builtins(self)
        self.argc = 0
        self.steps = 0
        self.max_steps = max_steps
        self._step_cap = max_steps if max_steps is not None else math.inf
        self._last_expression: tuple[MethodInfo | None, str, bool, ExpressionCode] | None = None
        self.on_async_error = on_async_error
        self._queue = Scheduler(self.clock)
        self._running = False
        self._adapter_wakeup: Callable[[], None] | None = None

    @property
    def current_error(self) -> rt.ErrorInfo | None:
        base = self.frames[-1].error_base if self.frames else 0
        return self.errors[-1] if len(self.errors) > base else None

    # ---------- ссылки ----------

    def deref(self, v):
        if isinstance(v, Cell):
            return v.value
        if isinstance(v, PropRef):
            return rt.get_prop(v.obj, v.name)
        if isinstance(v, IdxRef):
            return rt.get_index(v.obj, v.key)
        if isinstance(v, TmpRef):
            return self.tmp[v.index].value
        return v

    def store(self, target, value) -> None:
        if isinstance(target, Cell):
            target.value = value
        elif isinstance(target, PropRef):
            rt.set_prop(target.obj, target.name, value)
        elif isinstance(target, IdxRef):
            rt.set_index(target.obj, target.key, value)
        elif isinstance(target, TmpRef):
            self.tmp[target.index].value = value
        else:
            raise VMError(f"Assign: приемник не является ссылкой ({target!r})")

    def pop(self):
        if not self.stack:
            raise VMError("Чтение из пустого стека")
        return self.stack.pop()

    def popv(self):
        return self.deref(self.pop())

    def pop_args(self) -> list:
        n = self.argc
        self.argc = 0
        if n > len(self.stack):
            raise VMError(f"ArgNum {n}, а на стеке {len(self.stack)} значений")
        args = self.stack[len(self.stack) - n :] if n else []
        del self.stack[len(self.stack) - n :]
        return args

    def const(self, i: int):
        source = self.frames[-1].expression if self.frames else None
        return (source or self.p).constants[i][1]

    # ---------- вызовы ----------

    def param_default(self, pinfo):
        if pinfo.default is not None:
            return self.p.constants[pinfo.default][1]  # и при вызове из Вычислить
        return {"Истина": True, "Ложь": False, "NULL": rt.NULL}.get(pinfo.default_kind)

    def enter(self, m_index: int, args: list, push_result: bool, return_pc: int) -> int:
        m = self.p.methods[m_index]
        if len(self.frames) > MAX_DEPTH:
            raise rt.EmulatorLimit(f"глубина вызовов больше {MAX_DEPTH} ({m.name}) — предел эмулятора: в 1С глубокая "
                                   f"рекурсия кончается «Переполнение стека встроенного языка» на глубине, которая "
                                   f"зависит от стека процесса")
        if len(args) > len(m.params):
            raise VMError(f"{m.name}: аргументов {len(args)}, параметров {len(m.params)}")
        cells: list[Cell] = []
        frame_errors = len(self.errors)
        for i, pinfo in enumerate(m.params):
            if i < len(args) and args[i] is not rt.SKIPPED:
                a = args[i]
                if isinstance(a, Cell) and not (pinfo.by_val or m.is_async):
                    cells.append(a)  # по ссылке: параметр и переменная вызывающего — одна ячейка
                elif isinstance(a, (PropRef, IdxRef)) and not (pinfo.by_val or m.is_async):
                    cells.append(RefCell(a))  # свойство и элемент коллекции — тоже по ссылке, как в 1С
                else:
                    cells.append(Cell(self.deref(a)))
            else:
                # не передан или пропущен (Ф(1, , 3)): значение по умолчанию, без него — Неопределено, как в 1С
                cells.append(Cell(self.param_default(pinfo)))
        cells += [Cell() for _ in range(len(m.locals) - len(m.params))]
        self.frames.append(
            Frame(m, cells, return_pc, push_result, len(self.stack), len(self.tmp), len(self.handlers), frame_errors,
                  promise=self._queue.promise() if m.is_async else None)
        )
        return m.entry

    def enter_expression(self, text: str, return_pc: int, *, execute: bool = False) -> int:
        """Отдельный код и стек ошибок, те же ячейки и общий счётчик шагов. Вложение без рекурсии Python."""
        if len(self.frames) > MAX_DEPTH:
            raise rt.EmulatorLimit(f"{'Выполнить' if execute else 'Вычислить'}: глубина вызовов больше {MAX_DEPTH}")
        caller = self.frames[-1]
        # У вложенного фрагмента могут быть другие имена ячеек даже при том же вызывающем методе.
        outer = caller.expression.names if caller.expression else None
        cached = self._last_expression if outer is None else None
        if cached and cached[0] is caller.method and cached[1] == text and cached[2] == execute:
            expression = cached[3]
        else:
            expression = compile_expression(text, self.p, caller.method, absent_functions=self.env.absent_functions,
                                            execute=execute, outer=outer)
            if outer is None:
                self._last_expression = caller.method, text, execute, expression
        cells = caller.cells.copy()
        cells.extend(Cell() for _ in range(len(expression.names) - len(cells)))
        self.frames.append(Frame(caller.method, cells, return_pc, not execute, len(self.stack), len(self.tmp),
                                 len(self.handlers), len(self.errors), line=caller.line, col=caller.col, expression=expression))
        return 0

    @contextmanager
    def _execution(self, *, event=False):
        if self._running:
            raise RuntimeError("ВМ уже выполняет код")
        self._running = True
        token = rt._environment.set(self.env)
        vm_token = active_vm.set(self)
        try:
            yield
            self.check_clean()
        except BaseException as error:
            self.frames.clear()
            self.stack.clear()
            self.tmp.clear()
            self.handlers.clear()
            self.errors.clear()
            self.argc = 0
            if not (event and isinstance(error, rt.OneCError)):
                self._queue.reset()
            if not isinstance(error, CallError):
                self.files.close_all()
            raise
        finally:
            active_vm.reset(vm_token)
            rt._environment.reset(token)
            self._running = False

    def _require_idle(self):
        if self._queue.has_work or self._queue.waiting:
            raise RuntimeError("ВМ ожидает обработки событий через drain")

    def call(self, name: str, *args):
        """Обычный вызов из Python. Дожидается результата асинхронной точки входа."""
        self._require_idle()
        return self._invoke(name, args, event=False)

    def dispatch(self, name: str, *args):
        """Выполняет обработчик до возврата или первого Ждать. Очередью управляет приложение."""
        try:
            return self._invoke(name, args, event=True)
        finally:
            self._wake_adapter()

    def _wake_adapter(self):
        if self._adapter_wakeup and self._queue.has_work:
            self._adapter_wakeup()

    def _invoke(self, name, args, *, event):
        idx = self.p.method_index(name)
        m = self.p.methods[idx]
        if len(args) > len(m.params):
            raise rt.OneCError(f"Слишком много фактических параметров в вызове {m.name}")
        if len(args) < m.required:
            raise rt.OneCError(f"Недостаточно фактических параметров в вызове {m.name}")
        cells = [Cell(a) for a in rt.vm_arguments(args)]
        with self._execution(event=event):
            pc = self.enter(idx, cells, m.is_func, -1)
            self._execute(pc)
            result = self.pop() if m.is_func else None
            if not event:
                self._drain(final=True)
                # Прямой возврат внешнего обещания не оставляет ожидающих кадров.
                # Его чтение тоже завершает сеанс при ошибке строгого вызова.
                if m.is_async and m.is_func:
                    return result.result()
            return result

    def run_main(self) -> None:
        self._require_idle()
        with self._execution():
            self.frames.append(Frame(None, self.module_cells, -1, False, 0, 0, 0))
            self._execute(self.p.main_entry)
            self._drain(final=True)

    def check_clean(self) -> None:
        if self.frames or self.stack or self.tmp or self.handlers or self.errors or self.argc:
            raise VMError(
                f"После выполнения не пусто: стек {len(self.stack)}, Tmp {len(self.tmp)}, "
                f"кадров {len(self.frames)}, обработчиков {len(self.handlers)}, ошибок {len(self.errors)}, ArgNum {self.argc}"
            )

    # ---------- исключения ----------

    def handle(self, err: rt.OneCError) -> int:
        """Передаёт ошибку ближайшему обработчику Попытка или пробрасывает выше."""
        boundary = self.handlers[-1].frames if self.handlers else 0
        for i in range(len(self.frames) - 1, boundary - 1, -1):
            frame = self.frames[i]
            if frame.promise is None:
                continue
            failure = err.info()
            if not frame.method.is_func:
                # Ошибка процедуры поступит приложению в своём месте очереди.
                self._queue.notify(frame.promise, frame.method.name, failure)
                failure = None
            del self.frames[i + 1:]
            del self.stack[frame.stack_base:]
            del self.tmp[frame.tmp_base:]
            del self.errors[frame.error_base:]
            self.argc = 0
            return self.leave(frame, failure)
        if not self.handlers:
            raise err
        h = self.handlers.pop()
        del self.frames[h.frames :]
        del self.stack[h.stack :]
        del self.tmp[h.tmp :]
        del self.errors[h.errors :]  # обработчики, из которых ошибка вылетела, закончились
        self.argc = 0
        self.errors.append(err.info())
        return h.addr

    # ---------- исполнение ----------

    def suspend(self, frame: Frame, pc: int, value) -> int:
        if frame.promise is None:
            raise VMError("Ждать вне асинхронного метода")
        stack = self.stack[frame.stack_base:]
        for i, v in enumerate(stack):
            if isinstance(v, TmpRef):
                stack[i] = TmpRef(v.index - frame.tmp_base)
        handlers = [Handler(h.addr, 1, h.stack - frame.stack_base, h.tmp - frame.tmp_base, h.errors - frame.error_base)
                    for h in self.handlers[frame.handler_base:]]
        task = Continuation(frame, pc, value, stack, self.tmp[frame.tmp_base:], handlers, self.errors[frame.error_base:])
        self._queue.suspend(task)
        del self.stack[frame.stack_base:]
        del self.tmp[frame.tmp_base:]
        del self.handlers[frame.handler_base:]
        del self.errors[frame.error_base:]
        self.frames.pop()
        if frame.push_result:
            self.stack.append(frame.promise)
        caller = frame.return_pc
        frame.return_pc, frame.push_result = -1, False
        frame.stack_base = frame.tmp_base = frame.handler_base = frame.error_base = 0
        return caller

    def promise(self) -> rt.Promise:
        """Создаёт внешнее обещание для этой ВМ."""
        return self._queue.promise(external=True)

    def resolve(self, promise: rt.Promise, value=None) -> None:
        """Передаёт итоговое значение из Python. Продолжения выполнит drain."""
        if isinstance(value, rt.Promise):
            raise TypeError("Для resolve нужно итоговое значение")
        self._queue.complete_external(promise, to_vm(value), None)
        self._wake_adapter()

    def reject(self, promise: rt.Promise, error: rt.OneCError) -> None:
        """Отказ внешнего источника будет виден в точке Ждать."""
        if not isinstance(error, rt.OneCError):
            raise TypeError("Для reject нужна ошибка OneCError")
        self._queue.complete_external(promise, None, error.info())
        self._wake_adapter()

    def pending_tasks(self) -> tuple[PendingTask, ...]:
        """Снимок готовых записей в порядке очереди и ожидающих в порядке подписки."""
        return self._queue.pending_tasks()

    def cancel_pending(self) -> None:
        """Прервать сеанс событий и закрыть приём ответов на его обещания."""
        if self._running:
            raise RuntimeError("ВМ уже выполняет код")
        self._queue.reset()
        self.files.close_all()

    def _run_turn(self) -> rt.ErrorInfo | None:
        first_error = None
        for task in self._queue.turn():
            if isinstance(task, Notification):
                if self.on_async_error is not None:
                    self.on_async_error(task.error)
                elif first_error is None:
                    first_error = task.error
                continue
            awaited = task.awaited
            self.stack, self.frames, self.tmp = task.stack, [task.frame], task.tmp
            self.handlers, self.errors = task.handlers, task.errors
            pc = task.pc
            try:
                self.stack.append(awaited.result() if isinstance(awaited, rt.Promise) else awaited)
            except rt.OneCError as error:
                if not error.line:
                    error.line, error.col = task.frame.line, task.frame.col
                pc = self.handle(error)
            if pc >= 0:
                self._execute(pc)
            self.check_clean()
        return first_error

    def run_turn(self) -> int:
        """Обработать один оборот очереди, при необходимости перейдя к ближайшему ответу."""
        with self._execution(event=True):
            size = self._queue.prepare_turn()
            error = self._run_turn()
            if error is not None:
                raise error.error()
            return size

    def drain(self, *, final: bool = False) -> bool:
        """Исполняет готовую очередь. False означает наличие ожидающих кадров. final запрещает паузу."""
        with self._execution(event=not final):
            return self._drain(final=final)

    def _drain(self, *, final: bool) -> bool:
        self.check_clean()
        first_error = None
        while self._queue.prepare_turn():
            error = self._run_turn()
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error.error()
        if final and self._queue.waiting:
            raise self._queue.stalled()
        return not self._queue.waiting

    def _execute(self, pc: int) -> None:
        while True:
            self.steps += 1
            if self.steps > self._step_cap:
                # Предел эмулятора, а не нарушение модели (VMError, код 3 у onecpp run): честный цикл
                # в 300 000 итераций — не поломка байт-кода
                raise StepLimit(
                    f"превышен лимит шагов ({self.max_steps}) — похоже на бесконечный цикл",
                    self.frames[-1].line if self.frames else 0,
                    col=self.frames[-1].col if self.frames else 0,
                )
            ins = (self.frames[-1].expression or self.p).code[pc]
            pc += 1
            try:
                pc = self.step(ins.op, ins.arg, pc)
            except rt.OneCError as err:
                if not err.line and self.frames:
                    err.line, err.col = self.frames[-1].line, self.frames[-1].col
                pc = self.handle(err)
            except rt.EmulatorLimit as err:
                if not err.line and self.frames:
                    err.line, err.col = self.frames[-1].line, self.frames[-1].col
                raise  # Попытка его не перехватывает
            except ArithmeticError as err:
                # Переполнение возможно и при обычной арифметике с Decimal, переданным через Python API.
                raise rt.EmulatorLimit(f"число вне пределов эмулятора ({type(err).__name__})",
                                       self.frames[-1].line if self.frames else 0) from None
            except MemoryError:
                raise rt.EmulatorLimit("эмулятору не хватило памяти", self.frames[-1].line if self.frames else 0) from None
            except VMError as err:
                line = self.frames[-1].line if self.frames else 0
                raise VMError(f"{err} (строка {line}, адрес {pc - 1})" if line else f"{err} (адрес {pc - 1})") from None
            if pc < 0 or not self.frames:
                return

    def step(self, op: str, arg, pc: int) -> int:  # noqa: C901 — диспетчер операций
        st = self.stack
        frame = self.frames[-1]
        if op == "LdConst":
            st.append(self.const(arg))
        elif op == "LdVar":
            st.append(frame.cells[arg])
        elif op == "LdModVar":
            st.append(self.module_cells[arg])
        elif op == "LdGlb":
            st.append(GlobalCell(self.const(arg)))
        elif op == "LdTrue":
            st.append(True)
        elif op == "LdFalse":
            st.append(False)
        elif op == "LdUndef":
            st.append(None)
        elif op == "LdSkip":
            st.append(rt.SKIPPED)
        elif op == "LdNull":
            st.append(rt.NULL)
        elif op == "LdProp":
            obj = self.popv()
            name = self.const(arg)
            rt.check_prop(obj, name)
            st.append(PropRef(obj, name))
        elif op == "LdIdx":
            key = self.popv()
            obj = self.popv()
            rt.check_index(obj, key)  # как у LdProp: Ф(М[99]) падает при вызове, М[99] = Ф() — до Ф()
            st.append(IdxRef(obj, key))
        elif op == "Assign":
            value = self.popv()
            self.store(self.pop(), value)
        elif op == "Add":
            b = self.popv()
            st.append(rt.add(self.popv(), b))
        elif op in ("Sub", "Mul", "Div", "Mod"):
            b = self.popv()
            st.append(rt.arith({"Sub": "-", "Mul": "*", "Div": "/", "Mod": "%"}[op], self.popv(), b))
        elif op in ("Cmp", "Neq"):
            b = self.popv()
            eq = rt.equal(self.popv(), b)
            st.append(eq if op == "Cmp" else not eq)
        elif op in ("Lt", "Gt", "Lte", "Gte"):
            b = self.popv()
            st.append(rt.compare({"Lt": "<", "Gt": ">", "Lte": "<=", "Gte": ">="}[op], self.popv(), b))
        elif op == "Neg":
            st.append(rt.negate(self.popv()))
        elif op == "Pos":
            st.append(rt.to_number(self.popv()))
        elif op == "Not":
            st.append(not rt.to_bool(self.popv()))
        elif op == "Jmp":
            return arg
        elif op == "JmpFalse":
            if not rt.to_bool(self.popv()):
                return arg
        elif op == "JmpTrue":
            if rt.to_bool(self.popv()):
                return arg
        elif op == "ArgNum":
            self.argc = arg
        elif op in ("CallLoc", "CallLocF"):
            return self.enter(arg, self.pop_args(), op == "CallLocF", pc)
        elif op in ("CallExport", "CallExportProc"):
            # В Вычислить вызов через точку проверяет метод объекта после вычисления аргументов.
            index, name = arg
            args = self.pop_args()
            if index is None:
                raise rt.OneCError(f"Метод объекта не обнаружен ({name})")
            method = self.p.methods[index]
            if not method.is_func and op == "CallExport":
                raise rt.OneCError(f"Обращение к процедуре объекта как к функции ({name})")
            if len(args) < method.required:
                raise rt.OneCError("Недостаточно фактических параметров")
            if len(args) > len(method.params):
                raise rt.OneCError("Слишком много фактических параметров")
            return self.enter(index, args, op == "CallExport", pc)
        elif op in ("CallGlb", "CallGlbF"):
            name = self.const(arg)
            args = [self.deref(a) for a in self.pop_args()]
            if name.lower() in EXECUTE_WORDS:
                if len(args) != 1 or args[0] is rt.SKIPPED or op != "CallGlb":
                    raise rt.EmulatorLimit(f"{name}: ожидается один фрагмент BSL")
                return self.enter_expression(rt.present(args[0]), pc, execute=True)
            if name.lower() in EVALUATE_WORDS:
                if len(args) != 1 or args[0] is rt.SKIPPED or op != "CallGlbF":
                    raise rt.EmulatorLimit(f"{name}: ожидается одно выражение")
                return self.enter_expression(rt.present(args[0]), pc)
            fn = self.builtins.get(name.lower())
            if fn is None:
                # Не ошибка 1С, а предел эмулятора: неизвестную функцию 1С не компилирует, а известную
                # (Формат, ЧислоПрописью…) выполняет — перехватывать это Попытка не должна
                raise rt.EmulatorLimit(f"функции {name} в эмуляторе нет — запустите программу в 1С или в OneScript (--engine oscript)")
            args = rt.fill_skipped(name, fn, args)
            rt.check_arity(name, fn, args)
            result = fn(*args)
            if isinstance(result, str):  # СтрЗаменить(С, "а", "аа") в цикле растёт, как и сцепка
                rt.check_length(len(result), f"результат {name}")
            if op == "CallGlbF":
                st.append(result)
        elif op in ("CallProc", "CallFunc"):
            raw = self.pop_args()
            obj = self.popv()
            name = self.const(arg)
            out = (len(raw) == 2 and (isinstance(obj, rt.Structure) or getattr(obj, "PROPERTY_OUT", False))
                   and rt.METHOD_ALIASES.get(name.lower(), name.lower()) == "свойство")
            keep = getattr(obj, "KEEPS_SKIPPED", False)  # тип различает пропуск и Неопределено (СписокЗначений)
            args = [(a if keep else None) if a is rt.SKIPPED or out and k == 1 else self.deref(a)
                    for k, a in enumerate(raw)]
            result = rt.call_method(obj, name, args, as_func=(op == "CallFunc"))
            if isinstance(result, str):
                rt.check_length(len(result), f"результат .{name}()")
            if out and isinstance(raw[1], (Cell, PropRef, IdxRef)):
                # Свойство(Ключ, НайденноеЗначение): второй параметр — по ссылке
                self.store(raw[1], rt.get_prop(obj, rt.present(args[0]).strip()) if result else None)
            if op == "CallFunc":
                st.append(result)
        elif op == "MakeArray":
            st.append(rt.Array(self.deref(a) for a in self.pop_args()))
        elif op == "New":
            args = [None if a is rt.SKIPPED else self.deref(a) for a in self.pop_args()]  # Структура("а,б", , 2)
            st.append(rt.new_object(self.const(arg), args))
        elif op == "PutTmp":
            if len(self.tmp) - frame.tmp_base != arg:
                raise VMError(f"PutTmp {arg}: глубина Tmp в кадре {len(self.tmp) - frame.tmp_base}")
            self.tmp.append(Cell())
        elif op == "LdTmp":
            st.append(TmpRef(frame.tmp_base + arg))
        elif op == "PopTmp":
            if len(self.tmp) - frame.tmp_base < arg:
                raise VMError(f"PopTmp {arg}: в кадре только {len(self.tmp) - frame.tmp_base}")
            del self.tmp[len(self.tmp) - arg :]
        elif op == "Iter":
            st.append(rt.iterate(self.popv()))
        elif op == "Next":
            ref = self.pop()
            it = self.deref(ref)
            if not isinstance(it, rt.Iterator):
                raise VMError("Next: в переменной не итератор")
            if it.pos < len(it.items):
                self.store(ref, it.items[it.pos])
                it.pos += 1
                st.append(True)
            else:
                st.append(False)
        elif op == "Ret":
            frame.ret = self.popv()
        elif op == "Await":
            return self.suspend(frame, pc, self.popv())
        elif op == "LineNum":
            frame.line = arg
            frame.col = self.p.code[pc - 1].col
        elif op == "BlckEnd":
            pass
        elif op == "End":
            return self.leave(frame)
        elif op == "Try":
            self.handlers.append(Handler(arg, len(self.frames), len(st), len(self.tmp), len(self.errors)))
        elif op == "EndTry":
            if len(self.handlers) <= frame.handler_base:
                raise VMError("EndTry без открытой Попытка в этом кадре")
            self.handlers.pop()
        elif op == "EndCatch":
            if len(self.errors) <= frame.error_base:
                raise VMError("EndCatch вне обработчика Исключение в этом кадре")
            self.errors.pop()
        elif op == "Raise":
            # arg — число аргументов формы ВызватьИсключение(Текст, Категория, …) (0 — ВызватьИсключение Текст)
            values = [None if v is rt.SKIPPED else self.deref(v) for v in reversed([self.pop() for _ in range(max(arg, 1))])]
            rt.raise_args(values)
            code = rt.present(values[2]) if len(values) > 2 else ""
            details = rt.present(values[3]) if len(values) > 3 else ""
            cause = values[4] if len(values) > 4 else None
            raise rt.OneCError(rt.present(values[0]), code=code, details=details,
                               cause=replace(cause) if cause is not None else None)
        elif op == "Pop":
            self.pop()
        elif op == "Limit":
            raise rt.EmulatorLimit(f"{self.const(arg)} — в эмуляторе нет: запустите программу в 1С или в OneScript")
        elif op == "NewDyn":
            args = [None if a is rt.SKIPPED else self.deref(a) for a in self.pop_args()]
            kind = args[0]
            name = kind.name if isinstance(kind, rt.TypeValue) else rt.present(kind)
            params = args[1] if len(args) > 1 else None
            array_params = isinstance(params, rt.Array) or getattr(params, "ARRAY_ITEMS", False)
            st.append(rt.new_object(name, list(params.items) if array_params else [], dynamic=True))
        elif op == "ReRaise":
            if self.current_error is None:
                raise VMError("ReRaise вне обработчика Исключение")
            # Та же ошибка с той же строкой, а не строка ВызватьИсключение;.
            raise self.current_error.error()
        else:
            raise VMError(f"Неизвестная операция {op}")
        return pc

    def leave(self, frame: Frame, failure: rt.ErrorInfo | None = None) -> int:
        name = frame.method.name if frame.method else "тела модуля"
        if len(self.stack) != frame.stack_base:
            raise VMError(f"Нарушен баланс стека при выходе из {name}: {len(self.stack) - frame.stack_base:+d}")
        if len(self.tmp) != frame.tmp_base:
            raise VMError(f"Утечка временных переменных Tmp при выходе из {name}: {len(self.tmp) - frame.tmp_base}")
        if len(self.handlers) != frame.handler_base:
            raise VMError(f"Незакрытая Попытка при выходе из {name}")
        if len(self.errors) != frame.error_base:
            raise VMError(f"Незакрытый обработчик Исключение при выходе из {name}")
        self.frames.pop()
        if frame.promise is not None:
            self._queue.complete(frame.promise, frame.ret, failure)
            frame.ret = frame.promise
        if frame.push_result:
            self.stack.append(frame.ret)
        return frame.return_pc


def run(program: Program, entry: str | None = None, *args):
    """Выполнить тело модуля, затем (если задано) метод entry; вернуть (результат, vm)."""
    vm = VM(program)
    vm.run_main()
    result = vm.call(entry, *args) if entry else None
    return result, vm
